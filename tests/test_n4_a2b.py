"""Power transform, CQR and reporting invariants without training or archived weights."""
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

from retention_moe.analysis.interval_calibration import expand_rul_interval
from retention_moe.analysis.n4_a2b import check_calibration_devices, fit_cqr, rul_metrics, summarize_seeds
from retention_moe.models.retnet.model import N4A2B
from retention_moe.models.shared.power_time import PowerTime, batch_gamma
from retention_moe.models.shared.rul_cdf import crps_matrix, mixture_weights, summarize_cdf
from retention_moe.statistics.bfre import FEATURES
from retention_moe.statistics.gamma_clock import ConditionalGamma
from retention_moe.training.losses import n4_objective


class Uniform:
    @staticmethod
    def score_terms(x):
        return x / 100, np.log1p(-x / 100), np.log(np.full_like(x, 0.01))


class PowerTimeTests(unittest.TestCase):
    def setUp(self):
        self.grid = torch.tensor([0., 0.5, 5., 20., 45., 80., 100.], dtype=torch.double)
        self.base = self.grid.expand(2, -1) / 100
        self.levels = [0.1, 0.5, 0.9]

    def test_identity_matches_statistical_baseline(self):
        grid = self.grid
        base = torch.stack([self.base[0], torch.tensor([0., 0., .02, .05, .6, .6, 1.], dtype=grid.dtype)])
        zero = grid.new_zeros(2)
        weights = mixture_weights(zero, zero)
        edges = torch.arange(1, len(grid))
        expected = summarize_cdf(grid, base, weights, edges, self.levels)
        dist = PowerTime(grid, base, zero, zero)
        actual = dist.summarize(edges, self.levels)
        for key in actual:
            torch.testing.assert_close(actual[key], expected[key])
        y, known = grid.new_tensor([21., 79.]), torch.tensor([True, False])
        matrix = crps_matrix(grid, base, y, known)
        crps = (weights[:, None] @ matrix @ weights[:, :, None]).ravel()
        torch.testing.assert_close(dist.crps(y[:, None], known[:, None], y[:, None]).ravel(), crps)

    def test_power_preserves_mean_and_transports_all_outputs(self):
        a = self.grid.new_full((2,), np.log(1.2))
        c = self.grid.new_tensor([0., np.log(2.)])
        dist = PowerTime(self.grid, self.base, a, c)
        out = dist.summarize([1, 2, 3, 4, 5, 6], self.levels)
        np.testing.assert_allclose(out["rul_mu"], [[60.], [60.]])
        np.testing.assert_allclose(out["rul_variance"].ravel(), [1200., 2880.])
        np.testing.assert_allclose(out["rul_quantiles"], [[12., 60., 108.], [1.8, 45., 145.8]])
        time = torch.linspace(0., 200., 501, dtype=torch.double)
        cdf = dist.cdf(time)
        self.assertTrue((cdf.diff() >= 0.).all())
        np.testing.assert_allclose(cdf[1], np.sqrt(time.numpy() / 180).clip(max=1))
        torch.testing.assert_close(out["failure_pmf"].cumsum(1), out["failure_cdf"])
        torch.testing.assert_close(out["survival"], 1 - out["failure_cdf"])

    def test_inverse_jacobian_censoring_and_transformed_crps(self):
        # For p=2 the transformed uniform has F(t)=sqrt(t/150).
        a = self.grid.new_zeros(2, requires_grad=True)
        c = self.grid.new_full((2,), np.log(2.), requires_grad=True)
        y = self.grid.new_tensor([37.5, 37.5])
        known = torch.tensor([True, False])

        def scores(a, c):
            return PowerTime(self.grid, self.base, a, c).scores(y, known, Uniform())

        out = scores(a, c)
        np.testing.assert_allclose(out["nll"].detach(), np.log([150., 2.]))
        np.testing.assert_allclose(out["pit"].detach(), [0.5, 0.5])
        np.testing.assert_allclose(out["crps_h"].detach(), [12.5, 4.6875])
        self.assertTrue(torch.autograd.gradcheck(lambda x, z: tuple(scores(x, z).values()), (a, c)))
        (out["nll"] + out["crps_h"] / 100).sum().backward()
        for value in (a, c):
            self.assertTrue(torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0)

    def test_mixed_gamma_folds_keep_separate_clocks_and_finite_gradients(self):
        clocks = [ConditionalGamma(np.array([[[rate], [2 * rate]]]), np.ones((1, 2, 1)),
                                   np.array([growth]), np.array([0.1]), np.array([0.5, 0.5]))
                  for rate, growth in ((.001, .002), (.002, .003))]
        params = torch.utils.data.default_collate([
            dict(vars(clock), rate=clock.rate[0], gap=clock.gap[0]) for clock in clocks])
        grid = torch.arange(0., 4002., 2., dtype=torch.double)
        base = torch.from_numpy(np.concatenate([clock.cdf(grid.numpy()) for clock in clocks]))
        a = grid.new_tensor([0.12, -0.1], requires_grad=True)
        c = grid.new_tensor([-0.2, 0.3], requires_grad=True)
        dist = PowerTime(grid, base, a, c)
        y = grid.new_tensor([420., 295.])
        out = dist.scores(y, torch.tensor([True, False]), batch_gamma(params))
        x = dist.inverse_log(y[:, None]).detach().exp().numpy()
        _, _, log_f = clocks[0].score_terms(x[0])
        _, log_s, _ = clocks[1].score_terms(x[1])
        np.testing.assert_allclose(out["nll"].detach(), [-log_f[0] - np.log(x[0, 0] / 420.) - 0.2, -log_s[0]])
        (out["nll"].sum() + out["crps_h"].sum() / 100 + dist.cdf(grid[:5]).sum()).backward()
        for value in (a, c):
            self.assertTrue(torch.isfinite(value.grad).all())

    def test_zero_heads_and_mean_only(self):
        cfg = SimpleNamespace(d_model=16, history_window=3, relative_time_encoding=True, dropout=0.,
                              n_heads=2, d_ff=32, e_layers=1, fhmr_gamma_init=0.01, mean_only=True,
                              candidates=["Von"], rul_quantiles_tuple=self.levels)
        model = N4A2B(torch.nn.Identity(), cfg, self.grid, [2, 4]).eval()
        batch = dict(history=torch.ones(2, 2, 8, 1, len(FEATURES)), marks=torch.zeros(2, 2, 8, 2),
                     base=self.base)
        with torch.no_grad():
            initial = model(batch)
            self.assertTrue((initial["a"] == 0).all() and (initial["c"] == 0).all())
            model.lifetime.readouts[1].bias.fill_(2.)
            model.lifetime.readouts[0].bias.fill_(0.1)
            model.lifetime.gates[0][-1].weight.zero_()
            out = model(batch)
        self.assertTrue((out["c"] == 0).all())
        np.testing.assert_allclose(out["rul_mu"], 50 * np.exp(0.1))
        self.assertFalse(model.lifetime.readouts[1].weight.requires_grad)

    def test_regularization_is_device_weighted(self):
        outputs = dict(a=torch.tensor([1., 0., 0.]), c=torch.tensor([2., 0., 0.]), gate_penalty=torch.zeros(3))
        batch = dict(weight=torch.tensor([1.5, .75, .75]))
        scores = dict(nll=torch.tensor([1., 3., 3.]), crps_h=torch.zeros(3))
        self.assertAlmostEqual(n4_objective(outputs, batch, scores, 0.2)["loss"].item(), 2.5)


class CalibrationTests(unittest.TestCase):
    def test_dedicated_pair_only(self):
        split = dict(train=["t"], calibration=["a", "b"], val=["v"], test=["x"])
        check_calibration_devices(split, ["b", "a"])
        for names in (["a"], ["a", "v"], ["a", "x"], ["a", "t"], ["a", "b", "c"]):
            with self.assertRaises(ValueError):
                check_calibration_devices(split, names)
            with self.assertRaises(ValueError):
                check_calibration_devices(dict(split, calibration=names), names)

    def test_per_model_window_rank_clipping_and_metrics(self):
        def device(y, hi):
            return dict(rul=np.array(y), known=np.array([True, True, False]),
                        rul_quantiles=np.tile([1., 4., hi], (3, 1)))

        fits = fit_cqr({name: [device([2., 10., 90.], hi), device([3., 8., 99.], hi)]
                        for name, hi in (("A0", 12.), ("A2B", 7.))}, [.1, .5, .9])
        self.assertEqual(fits["A0"]["rul_offset_h"], 0.)
        self.assertEqual(fits["A2B"], dict(rul_offset_h=3., rul_rank=4, rul_scores=4))
        pred = device([2., 10., 90.], 7.)
        raw = pred["rul_quantiles"][:, [0, 2]]
        pred.update(rul_mu=np.array([4., 7., 5.]), rul_interval_raw=raw,
                    rul_interval_calibrated=expand_rul_interval(raw, 3.))
        stats = rul_metrics(pred)
        self.assertEqual(stats["bias_h"], -0.5)
        self.assertAlmostEqual(stats["rmse_h"], np.sqrt(6.5))
        self.assertEqual(stats["picp80_raw"], 0.5)
        self.assertEqual(stats["interval_score80_raw_h"], 21.)
        self.assertEqual(stats["picp80_calibrated"], 1.)
        self.assertEqual(stats["mpiw80_calibrated_h"], 10.)
        self.assertEqual(stats["interval_score80_calibrated_h"], 10.)

    def test_split_summaries_are_separate_and_exclude_smoke(self):
        seeds = [42, 44, 45, 46, 47]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, seed in enumerate(seeds):
                folder = root / f"seed_{seed}"
                folder.mkdir()
                config = dict(seed=seed, smoke=None, n4=dict(mean_only=False))
                (folder / "config.json").write_text(json.dumps(config))
                for role, value in (("val", 10.), ("test", 20.)):
                    (folder / role).mkdir()
                    table = pd.DataFrame(dict(seed=seed, variant=["A0", "A1-S", "A2B"],
                                              mae_h=value + index, crps_h=value))
                    table.to_csv(folder / role / "comparison.csv", index=False)
            with redirect_stdout(StringIO()):
                summarize_seeds(root, seeds)
            for role, value in (("val", 12.), ("test", 22.)):
                table = pd.read_csv(root / role / "summary.csv")
                np.testing.assert_allclose(table.mae_h_mean, value)
                np.testing.assert_allclose(table.mae_h_std, np.sqrt(2.5))
            config["smoke"] = "quick"
            (folder / "config.json").write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                summarize_seeds(root, seeds)


if __name__ == "__main__":
    unittest.main()
