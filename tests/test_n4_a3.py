"""Physical labels, private/shared gradients and A2C equivalence for N4-A3."""
import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import pandas as pd
import torch
from torch import nn

import run_n4_a3
from retention_moe.analysis.n4_a3 import METRICS, summarize_seeds
from retention_moe.cfp_hi.features import Measurements
from retention_moe.cfp_hi.weak_labels import weak_labels
from retention_moe.models.retnet.model import N4A2C, N4A3
from retention_moe.statistics.bfre import FEATURES
from retention_moe.training.hi import HIEpoch, auxiliary_gradient, hi_loss
from retention_moe.training.optimization import save_json
from retention_moe.training.taskwise import train_n4_lifetime


class LabelTests(unittest.TestCase):
    def setUp(self):
        t = np.array([0., 1., 2., 4., 7., 29., 30., 31., 32., 33., 34.])
        base = np.array([10., -5., 2., 1.])
        threshold = abs(base) * [.05, .2, .2, .2]
        raw = np.tile(base + threshold * [-1., -.5, -.25, .2], (len(t), 1))
        self.data = Measurements("A", t, raw, np.ones_like(raw, bool), base, threshold, 1.)
        self.anchors = np.arange(len(t))

    def test_causality_sign_baseline_and_original_grid(self):
        data = self.data
        labels = weak_labels(data, self.anchors)
        self.assertEqual(labels["hi_valid"][:4].tolist(), [False, False, False, True])
        evidence = 1. - .5 * .75 * .8
        self.assertAlmostEqual(labels["cfp"][3], evidence)
        self.assertAlmostEqual(labels["hi"][4], evidence * (1. - np.exp(-5. / 24.)))
        data.raw[0] = data.raw[5:] = 500.
        sparse = weak_labels(data, [1, 4, 10])
        for k in labels:
            np.testing.assert_array_equal(sparse[k][:2], labels[k][[1, 4]])
        self.assertEqual(sparse["cfp"][-1], 1.)

    def test_missing_and_recovery_never_reverse_hi(self):
        data = self.data
        data.mask[5, 2] = False
        data.raw[6, 2] = np.nan
        data.raw[7:] = data.baseline
        labels = weak_labels(data, self.anchors)
        self.assertFalse(labels["hi_valid"][5:9].any())
        self.assertTrue(labels["hi_valid"][9:].all())
        self.assertEqual(labels["cfp"][-1], 0.)
        np.testing.assert_array_equal(labels["hi"][4:], labels["hi"][4])
        self.assertTrue((np.diff(labels["hi"]) >= 0.).all())


def constraints(hi, devices, time, *, valid=None, cfp=None):
    return dict(hi=torch.tensor(hi), cfp=torch.tensor(hi if cfp is None else cfp),
                device_index=torch.tensor(devices), anchor_time_h=torch.tensor(time),
                hi_valid=torch.tensor(valid if valid is not None else [True] * len(hi)))


class GradientTests(unittest.TestCase):
    def test_constraints_count_satisfied_terms_once_and_filter_pairs(self):
        q = torch.tensor([.3, .35, .9, .1, .1])
        batch = constraints([.1, .8, .85, .4, 1.], [1, 2, 1, 2, 3], [0., 100., 0., 101., 0.],
                            valid=[True, True, True, True, False], cfp=[.4] * 5)
        # Only (1,0) qualifies. High anchor 2 has the same device as 0 and is too far from 3.
        loss, pairs, count = hi_loss(q, batch, "full")
        self.assertEqual((pairs, count), (1, 4))
        self.assertAlmostEqual(loss.item(), (.05 + .1 + .45 + 0.) / 4)
        self.assertEqual(hi_loss(q, batch, "cfp"), (None, 0, 0))
        self.assertEqual(hi_loss(q, batch, "no-proj")[1:], (pairs, count))

    def test_threshold_pair_and_cfp_boundaries(self):
        batch = constraints([.5, .5], [1, 2], [100., 0.], cfp=[.1, 0.])
        loss, pairs, count = hi_loss(torch.tensor([.3, .4]), batch, "cfp")
        self.assertEqual((pairs, count), (1, 3))
        self.assertAlmostEqual(loss.item(), (.2 + .1 + .2) / 3)
        batch["hi"] = torch.tensor([.3, .2], dtype=torch.double)
        self.assertEqual(hi_loss(torch.tensor([.3, .4]), batch, "full")[1:], (1, 1))

    def test_global_projection_budget_zero_and_aligned_gradients(self):
        g = torch.tensor([3., 4.])
        for h, expected in ((-g, g * 0.), (g * 0., g * 0.), (.1 * g, .1 * g), (g, .25 * g),
                            (torch.tensor([-7., -1.]), torch.tensor([-1., .75]))):
            v, conflict, ratio = auxiliary_gradient(g, h, .25, project=True)
            torch.testing.assert_close(v, expected)
            self.assertEqual(conflict, bool(g.dot(h) < 0))
            self.assertLessEqual(ratio, .25)
            self.assertGreaterEqual(g.dot(g + v), g.dot(g))
        v, _, ratio = auxiliary_gradient(g * 0., g, .25, project=False)
        torch.testing.assert_close(v, g * 0.)
        self.assertEqual(ratio, 0.)

    def test_private_gradients_cross_parameter_projection_and_skipped_adamw(self):
        for variant in N4A3.variants:
            net = nn.Module()
            net.x = nn.Parameter(torch.ones(1))
            net.y = nn.Parameter(torch.ones(1))
            net.hi_head = nn.Linear(1, 1, bias=False)
            net.readouts = nn.Linear(1, 1, bias=False)
            for head in (net.hi_head, net.readouts):
                nn.init.ones_(head.weight)
            optimizer = torch.optim.AdamW(net.parameters(), lr=.1)
            epoch = HIEpoch(net, SimpleNamespace(aux_variant=variant, aux_rho=.25, grad_clip=.2))
            batch = constraints([0.], [1], [0.])
            epoch.backward(net.readouts(net.x + 0. * net.y).sum(), net.hi_head(.4 - net.x + net.y), batch)
            delta = .25 / np.sqrt(2.)
            expected = [1. - delta, delta] if variant == "no-proj" else [1., .25]
            np.testing.assert_allclose([net.x.grad.item(), net.y.grad.item()], expected)
            self.assertEqual(net.readouts.weight.grad.item(), 1.)
            self.assertAlmostEqual(net.hi_head.weight.grad.item(), .2, places=5)
            self.assertEqual(epoch.metrics()["conflict_rate"], 1.)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            saved = net.hi_head.weight.detach().clone()
            epoch.backward(net.readouts(net.x).sum(), net.hi_head(net.y), constraints([.5], [1], [0.]))
            optimizer.step()
            self.assertIsNone(net.hi_head.weight.grad)
            torch.testing.assert_close(saved, net.hi_head.weight, rtol=0., atol=0.)
            self.assertEqual(epoch.metrics()["aux_batches"], 1)


class ModelTests(unittest.TestCase):
    def test_initialization_training_and_removing_head(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        settings = json.loads((configs / "n4_a3.json").read_text())
        baseline = json.loads((configs / "n4_a2c.json").read_text())
        self.assertEqual({k: settings[k] for k in baseline}, baseline)
        cfg = SimpleNamespace(**settings, history_window=3, relative_time_encoding=True, dropout=0.,
                              fhmr_gamma_init=.01, rul_quantiles_tuple=[.1, .5, .9])
        cfg.d_model, cfg.e_layers, cfg.d_ff = 16, 1, 32
        grid = torch.arange(0., 4001., 5., dtype=torch.double)
        args = nn.Identity(), cfg, grid, [20, 40, 60]
        torch.manual_seed(42)
        original = N4A2C(*args)
        rng = torch.get_rng_state()
        batch = dict(history=torch.ones(2, 2, 8, 4, len(FEATURES)), marks=torch.zeros(2, 2, 8, 2),
                     gamma={k: torch.tensor([v, v], dtype=torch.double) for k, v in dict(
                         rate=[[.001, .002]], growth=[.002, .001], scale=[.09, .15],
                         weights=[1.], gap=[[.85, .77]]).items()})
        for variant, name in N4A3.variants.items():
            cfg.aux_variant = variant
            torch.manual_seed(42)
            model = N4A3(*args)
            self.assertEqual(model.variant, name)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for k, v in original.state_dict().items():
                torch.testing.assert_close(v, model.state_dict()[k], rtol=0., atol=0.)
            out = model(batch, summarize=False)
            self.assertEqual(tuple(out["q"].shape), (2,))
            out["q"].sum().backward()
            self.assertGreater(model.lifetime.embedding[0].weight.grad.norm(), 0.)
            self.assertIsNone(model.lifetime.readouts[0].weight.grad)
            with torch.no_grad():
                for head in model.lifetime.readouts:
                    head.weight.normal_(0., .01)
                before = model.eval()(batch)
                self.assertNotIn("q", before)
                model.lifetime.hi_head = None
                after = model(batch)
                deploy_model = N4A2C(*args).eval()
                deploy_model.load_state_dict(model.state_dict())
                deployed = deploy_model(batch)
                for key in ("a", "c", "rul_mu", "rul_variance", "rul_quantiles", "failure_cdf", "survival"):
                    for pred in (after, deployed):
                        torch.testing.assert_close(before[key], pred[key], rtol=0., atol=0.)


class SchedulerTests(unittest.TestCase):
    def test_cli_keeps_fixed_paths_and_separates_scheduled_runs(self):
        with TemporaryDirectory() as tmp:
            for schedule in ("none", "plateau", "cosine"):
                args = ["run_n4_a3.py", "--seed", "42", "--variant", "cfp", "--output-root", tmp]
                root = Path(tmp).resolve()
                if schedule != "none":
                    args.extend(["--lr-scheduler", schedule])
                    root /= f"lr-{schedule}"
                with patch("sys.argv", args), patch.object(run_n4_a3, "run_experiment") as run:
                    run_n4_a3.main()
                _, directory, _, _, _, settings, command = run.call_args.args
                self.assertEqual(directory, root / "N4-A3-CFP/seed_42")
                self.assertEqual(settings["lr_scheduler"], schedule)
                self.assertIn(f"--lr-scheduler {schedule}", command)
                self.assertIn(f'--output-root "{Path(tmp).resolve()}"', command)
                with patch("sys.argv", args + ["--plot-only"]), patch.object(run_n4_a3, "replot_experiment") as plot:
                    run_n4_a3.main()
                self.assertEqual(plot.call_args.args[1], directory)

    def test_epoch_rates_use_full_validation_loss_and_restore_best(self):
        class TinyA3(nn.Module):
            def __init__(self):
                super().__init__()
                self.grid = torch.zeros(1)
                self.lifetime = nn.ModuleDict(dict(shared=nn.Linear(1, 1), readouts=nn.Linear(1, 1),
                                                  hi_head=nn.Sequential(nn.Linear(1, 1), nn.Sigmoid())))
                self.validated = []

            def forward(self, batch, summarize):
                hidden = self.lifetime.shared(batch["history"])
                a = self.lifetime.readouts(hidden).ravel()
                if self.training:
                    return dict(a=a, c=a * 0., gate_penalty=a * 0., q=self.lifetime.hi_head(hidden).ravel())
                self.validated.append(self.lifetime.readouts.weight.detach().clone())
                # Only the gate penalty improves at epoch 2. NLL and CRPS stay constant.
                gate = .5 if len(self.validated) == 1 else .49
                return dict(a=a * 0., c=a * 0., gate_penalty=a * 0. + gate)

            def scores(self, out, batch):
                return dict(nll=2. + out["a"].square(), crps_h=out["a"] * 0. + 25.)

        settings = json.loads((run_n4_a3.ROOT / "configs/n4_a3.json").read_text())
        settings.update(epochs=10, patience=6, batch_size=1, train_seed=42, weight_decay=.001, aux_variant="full")
        cfg = SimpleNamespace(**settings)
        sample = dict(history=torch.ones(1), weight=1., hi=0., hi_valid=True, device_index=0, anchor_time_h=1.)
        for schedule in ("none", "plateau", "cosine"):
            cfg.lr_scheduler = schedule
            model = TinyA3()
            with TemporaryDirectory() as tmp:
                train_n4_lifetime(model, [sample, sample], [sample], cfg, Path(tmp), log_every=0)
                log = json.loads((Path(tmp) / "training.json").read_text())
            self.assertEqual(log["best_epoch"], 2)
            self.assertEqual(len(log["history"]), 8)
            torch.testing.assert_close(model.lifetime.readouts.weight, model.validated[1])
            rates = [item["lr"] for item in log["history"]]
            if schedule == "plateau":
                self.assertEqual(rates, [cfg.lr] * 6 + [cfg.lr * .5] * 2)
            elif schedule == "cosine":
                phase = np.pi * np.arange(8) / cfg.epochs
                np.testing.assert_allclose(rates, cfg.min_lr + (cfg.lr - cfg.min_lr) * (1 + np.cos(phase)) / 2)
            else:
                self.assertEqual(rates, [cfg.lr] * 8)


class SummaryTests(unittest.TestCase):
    seeds = (42, 44, 45, 46, 47)

    @staticmethod
    def make_run(root, seed, i, variant, name):
        folder = root / f"N4-{name}" / f"seed_{seed}"
        split = dict(train=["T"], calibration=["C", "D"], val=["V"], test=["X", "Y"])
        settings = dict(rate_only=False)
        if name != "A2C":
            settings.update(aux_variant=variant, hi_window_h=24., hi_tau_h=24., aux_rho=.25)
            train = dict(ranking_pairs=2, boundary_constraints=1, aux_batches=2, conflicts=1, aux_grad_ratio=.2)
            save_json(folder / "training.json", dict(history=[dict(train=train)]))
        save_json(folder / "config.json", dict(seed=seed, variant=name, n4=settings, smoke=None,
                                               seed_config=dict(seed=seed), fractions={}))
        save_json(folder / "A0/split_info.json", dict(device_split=split, feature_export_id="same", window_strides={}))
        save_json(folder / "interval_calibration.json", dict(calibration_devices=split["calibration"]))
        (folder / "cache/train").mkdir(parents=True)
        np.savez(folder / "cache/train/T.npz", training_ids=["U"], anchors=[1], rul=[9.], known=[True])
        (folder / "calibration").mkdir()
        for device in split["calibration"]:
            np.savez(folder / "calibration" / f"{device}_{name}.npz", anchor_index=[1], rul=[9.], known=[True])
        change = {"A2C": (0, 0), "A3": (-1, 0), "A3-CFP": (-2, 1), "A3-NoProj": (-1, 0)}
        mae, crps = change[name]
        for role in ("val", "test"):
            (folder / role).mkdir()
            rows = []
            for j, device in enumerate(split[role]):
                t = np.arange(1 + 2 * j)
                np.savez(folder / role / f"{device}_{name}.npz", anchor_index=t, anchor_time_h=t,
                         forecast_mu=t, rul=9. - t, known=t >= 0, a=t, c=t * 2.)
                row = {key: 0. for key in METRICS if not key.endswith("_std")}
                row.update(seed=seed, device=device, variant=name, anchors=len(t), late_anchors=0,
                           mae_h=10 + i + 10 * j + mae, crps_h=5 + i + crps)
                rows.append(row)
            pd.DataFrame(rows).to_csv(folder / role / "devices.csv", index=False)

    def test_paired_means_corrections_and_read_only_baseline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, seed in enumerate(self.seeds):
                for variant, name in {"baseline": "A2C", **N4A3.variants}.items():
                    self.make_run(root, seed, i, variant, name)
            baseline = root / "N4-A2C"
            files = {p: p.read_bytes() for p in baseline.rglob("*") if p.is_file()}
            with redirect_stdout(StringIO()):
                summarize_seeds(root, self.seeds, baseline)
            self.assertEqual(files, {p: p.read_bytes() for p in baseline.rglob("*") if p.is_file()})
            for role, expected in (("val", 11.), ("test", 16.)):
                output = root / "N4-A3" / role
                summary = pd.read_csv(output / "summary.csv").set_index("variant")
                self.assertEqual(summary.loc["A3", "mae_h_mean"], expected)
                self.assertAlmostEqual(summary.loc["A3", "mae_h_std"], np.sqrt(2.5))
                self.assertEqual(summary.loc["A3", "conflict_rate_mean"], .5)
                pairs = pd.read_csv(output / "paired_summary.csv").set_index(["variant", "reference"])
                self.assertEqual(pairs.loc[("A3", "A2C"), "mae_h_mean"], -1.)
                self.assertEqual(pairs.loc[("A3", "A2C"), "mae_h_improved"], 5)
                self.assertTrue(pairs.loc[("A3", "A2C"), "pareto_on_means"])
                self.assertFalse(pairs.loc[("A3-CFP", "A2C"), "pareto_on_means"])
                self.assertEqual(pairs.loc[("A3", "A3-NoProj"), "pareto_splits"], 0)
                self.assertEqual(len(pd.read_csv(output / "paired_deltas.csv")), 20)
                report = (output / "report.md").read_text(encoding="utf-8")
                self.assertIn(f"| A3 | {expected:.2f} ± 1.58", report)
                self.assertIn("| A3 − A2C | -1.00 ± 0.00 | 5/5", report)
            self.assertAlmostEqual(summary.loc["A2C", "a_device_std_mean"], np.sqrt(2 / 3) / 2)
            self.assertAlmostEqual(summary.loc["A2C", "a_group_std_mean"], np.sqrt(1 / 3 + .25))

            folder = root / "N4-A3-CFP/seed_42"
            np.savez(folder / "calibration/C_A3-CFP.npz", anchor_index=[2], rul=[9.], known=[True])
            with self.assertRaisesRegex(AssertionError, "unmatched anchor_index"):
                summarize_seeds(root, self.seeds, baseline)
            config = json.loads((folder / "config.json").read_text())
            save_json(folder / "config.json", dict(config, smoke="all"))
            with self.assertRaisesRegex(ValueError, "formal"):
                summarize_seeds(root, self.seeds, baseline)

    def test_summary_accepts_legacy_fixed_runs_and_rejects_mixed_schedules(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            baseline = root / "N4-A2C"
            configs = []
            for i, seed in enumerate(self.seeds[:2]):
                self.make_run(root, seed, i, "baseline", "A2C")
                for variant, name in N4A3.variants.items():
                    self.make_run(root, seed, i, variant, name)
                    configs.append(root / f"N4-{name}/seed_{seed}/config.json")

            def set_policy(path, policy, patience=3):
                data = json.loads(path.read_text())
                data["n4"].update(lr_scheduler=policy, lr_patience=patience, lr_decay_factor=.5, min_lr=3e-6)
                save_json(path, data)

            set_policy(configs[0], "none")
            summarize_seeds(root, self.seeds[:2], baseline)
            for path in configs:
                set_policy(path, "plateau")
            summarize_seeds(root, self.seeds[:2], baseline, lr_scheduler="plateau")
            with self.assertRaisesRegex(ValueError, "lr_scheduler"):
                summarize_seeds(root, self.seeds[:2], baseline, lr_scheduler="cosine")
            set_policy(configs[-1], "plateau", patience=8)
            with self.assertRaisesRegex(ValueError, "scheduler settings"):
                summarize_seeds(root, self.seeds[:2], baseline, lr_scheduler="plateau")


if __name__ == "__main__":
    unittest.main()
