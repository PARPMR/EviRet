"""Synthetic checks for the N4-A2C search. No archived weights or experiment data needed."""
import gc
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
import optuna
import pandas as pd
import torch

from retention_moe.analysis.n4_a1 import comparison
from retention_moe.analysis.n4_a2c_hyper import VARIANT, export_trials, rank_front, summarize_seeds
from retention_moe.experiments import n4_a2c_hyper as hyper
from retention_moe.training.optimization import save_json
from retention_moe.training.taskwise import _search_scheduler, train_n4_lifetime

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SEEDS = (42, 44, 45, 46, 47)


def joint_plan(trials):
    settings = json.loads((CONFIGS / "n4_a2c_hyper.json").read_text())
    splits = [dict(seed=s, seed_config=dict(seed=s, train_seed=42)) for s in SEEDS]
    return dict(splits=splits, n4={}, hyper=dict(settings, trials=trials))


class ToyLifetime(torch.nn.Module):
    """Constant validation scores with a changing correction penalty."""

    def __init__(self):
        super().__init__()
        self.lifetime = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.ones_(self.lifetime.weight)
        self.grid = torch.zeros(1)
        self.validated = []

    def forward(self, batch, summarize):
        a = self.lifetime(batch["history"]).ravel()
        if not self.training:
            self.validated.append(self.lifetime.weight.detach().clone())
        return dict(a=a, c=a * 0., gate_penalty=a * 0. + .5)

    def scores(self, out, batch):
        nll = out["a"].square() if self.training else torch.full_like(out["a"], 2.)
        return dict(nll=nll, crps_h=torch.full_like(nll, 25.))


class TrainingTests(unittest.TestCase):
    def fit(self, size, every, tune=True):
        cfg = SimpleNamespace(lr=.01, weight_decay=.001, train_seed=42, batch_size=4, micro_batch_size=size,
                              epochs=10, patience=4, lr_scheduler="plateau", lr_patience=2, grad_clip=1.,
                              correction_l2=.2)
        train = [dict(history=torch.tensor([i / 7]), weight=1.) for i in range(1, 8)]
        model = ToyLifetime()
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            train_n4_lifetime(model, train, train[-1:], cfg, Path(tmp), log_every=every, tune=tune)
            log = json.loads((Path(tmp) / "training.json").read_text())
        return model, log, out.getvalue().splitlines()

    def test_unpenalized_selection_plateau_early_stop_and_logging(self):
        model, log, lines = self.fit(2, 2)
        self.assertEqual([s.split()[1] for s in lines], ["1/10", "2/10", "4/10", "5/10"])
        self.assertEqual(log["best_epoch"], 1)
        self.assertEqual([row["lr"] for row in log["history"]], [.01] * 4 + [.005])
        for row in log["history"]:
            self.assertEqual(row["val"]["loss"], 2.25)
            self.assertGreater(row["train"]["loss"], row["train"]["nll"] + .25)
        torch.testing.assert_close(model.lifetime.weight, model.validated[0])
        self.assertFalse(torch.equal(model.validated[-1], model.validated[0]))
        full, _, quiet = self.fit(4, 0)
        self.assertEqual(quiet, [])
        torch.testing.assert_close(full.validated[-1], model.validated[-1])

    def test_legacy_validation_and_cosine_clock(self):
        _, legacy, _ = self.fit(4, 0, tune=False)
        self.assertGreater(legacy["history"][0]["val"]["loss"], 2.25)
        self.assertEqual(legacy["best_epoch"], 10)
        optimizer = torch.optim.AdamW(ToyLifetime().parameters(), lr=.01)
        cfg = SimpleNamespace(lr=.01, lr_scheduler="cosine")
        scheduler = _search_scheduler(optimizer, cfg)
        self.assertEqual(scheduler.T_max, 100)
        self.assertAlmostEqual(scheduler.eta_min, .0001)
        cfg.lr_scheduler = "none"
        self.assertIsNone(_search_scheduler(optimizer, cfg))


class SearchTests(unittest.TestCase):
    def test_space_and_conditional_patience(self):
        settings = json.loads((CONFIGS / "n4_a2c_hyper.json").read_text())
        self.assertEqual((settings["trials"], settings["startup_trials"]), (100, 15))
        first = settings["first_trial"]
        self.assertEqual(first["dropout"], .15)
        self.assertEqual(first["lr_scheduler"], "none")
        self.assertEqual(hyper.suggest(optuna.trial.FixedTrial(first), settings), first)
        plateau = dict(first, lr_scheduler="plateau", lr_patience=5, d_model=384)
        sampled = hyper.suggest(optuna.trial.FixedTrial(plateau), settings)
        self.assertEqual(sampled, plateau)
        self.assertEqual(hyper._settings({"n4": {}}, sampled, 4)["d_ff"], 768)
        self.assertEqual(settings["space"]["dropout"], [i / 20 for i in range(9)])

    def test_balanced_choice_and_ties(self):
        table = pd.DataFrame(dict(trial=[9, 2, 3], mae_h=[0., 5., 10.], crps_h=[100., 50., 0.]))
        self.assertEqual(rank_front(table).trial.tolist(), [2, 3, 9])
        flat = rank_front(table.assign(mae_h=1., crps_h=1.))
        self.assertTrue((flat.distance == 0).all())
        self.assertEqual(flat.trial.iloc[0], 2)

    def test_sqlite_resume_interrupted_trial_and_remaining_budget(self):
        plan = joint_plan(3)
        calls = []

        def simulate(cfg, folder, *args):
            i = SEEDS.index(cfg.seed)
            calls.append((cfg.seed, cfg.d_model, cfg.lr, cfg.train_seed))
            # The second proposal wins seed 42 alone but loses on the five-split means.
            first = folder.parent.name == "trial_000"
            epoch = i + 1
            save_json(folder / "training.json", dict(best_epoch=epoch, history=[dict(val={"loss": 1.})] * epoch))
            state = {"weight": torch.tensor([[float(cfg.seed if first else -1)]])}
            torch.save(dict(epoch=epoch, state_dict=state), folder / "lifetime.pt")
            if first:
                return dict(mae_h=2. + i, crps_h=10. - i)
            return dict(mae_h=1. if i == 0 else 8., crps_h=1. if i == 0 else 11.)

        def windows(root, directory, plan, split):
            (directory / f"seed_{split['seed']}").mkdir(exist_ok=True)
            return None, None

        # Optuna treats braces in some Windows TEMP paths as storage URL placeholders.
        with TemporaryDirectory(dir=Path.cwd()) as tmp, redirect_stdout(StringIO()), \
                patch.object(hyper, "search_windows", windows), patch.object(hyper, "_train_seed", simulate), \
                patch.object(hyper, "_lifetime", side_effect=lambda cfg, device: ToyLifetime()):
            root = Path(tmp)
            self.assertIsNone(hyper.search(root, root, plan, "cpu", max_trials=1))
            self.assertFalse((root / "selected.json").exists())
            self.assertEqual(len(list(root.rglob("*.pt"))), 5)
            study = optuna.load_study(study_name=f"N4-{VARIANT}-joint",
                                      storage=f"sqlite:///{(root / 'study.sqlite3').as_posix()}")
            self.assertEqual(study.trials[0].params, plan["hyper"]["first_trial"])
            self.assertEqual(study.trials[0].values, [4., 8.])
            # Simulate a writer dying with one uncommitted trial and a partial checkpoint.
            folder = hyper._folder(root, study.ask().number) / "seed_42"
            folder.mkdir(parents=True)
            (folder / "lifetime.pt").touch()
            chosen = hyper.search(root, root, plan, "cpu")
            self.assertEqual([t.state.name for t in study.trials], ["COMPLETE", "FAIL", "COMPLETE"])
            self.assertEqual(chosen["trial"], 0)
            self.assertAlmostEqual(chosen["mae_h_std"], np.sqrt(2.5))
            self.assertEqual(len(calls), 10)
            for group, trial in zip((calls[:5], calls[5:]), (study.trials[0], study.trials[2])):
                self.assertEqual(group, [(s, trial.params["d_model"], trial.params["lr"], 42) for s in SEEDS])
            for i, seed in enumerate(SEEDS):
                weights = torch.load(root / f"seed_{seed}" / "lifetime.pt", weights_only=True)
                self.assertEqual((weights["trial"], weights["seed"], weights["epoch"]), (0, seed, i+1))
                self.assertEqual(weights["state_dict"]["weight"].item(), seed)
            self.assertEqual(len(pd.read_csv(root / "trial_seeds.csv")), 10)
            self.assertFalse(list((root / "trials").rglob("*.pt")))
            self.assertFalse((folder / "lifetime.pt").exists())
            self.assertIn("Interrupted", pd.read_csv(root / "trials.csv").loc[1, "failure"])
            del study
            gc.collect()  # Release pooled SQLite handles before removing the Windows temp directory.

    def test_failed_and_dominated_cleanup_follows_commit(self):
        study = optuna.create_study(directions=["minimize", "minimize"])
        plan = joint_plan(4)
        windows = {s: (None, None) for s in SEEDS}

        def simulate(cfg, folder, *args):
            (folder / "lifetime.pt").touch()
            number = int(folder.parent.name.split("_")[1])
            if number == 2 and cfg.seed == 47:
                raise FloatingPointError("non-finite")
            mae, crps = [(10., 11.), (1., 3.), (0., 0.), (3., 1.)][number]
            return dict(mae_h=mae, crps_h=crps)

        with TemporaryDirectory() as tmp, patch.object(hyper, "_train_seed", simulate), redirect_stdout(StringIO()):
            root = Path(tmp)
            for expected in ({0}, {1}, {1}, {1, 3}):
                hyper.run_trial(study, root, plan, windows, "cpu", 4, 0)
                self.assertEqual({t.number for t in study.best_trials}, expected)
                retained = {hyper._folder(root, n) / f"seed_{s}" for n in expected for s in SEEDS}
                self.assertEqual({p.parent for p in root.rglob("*.pt")}, retained)
            self.assertEqual(export_trials(root, study, locked=True), 1)
            self.assertEqual(len(list(root.rglob("training.json"))), 20)
            table = pd.read_csv(root / "trials.csv")
            self.assertIn("non-finite", table.loc[2, "failure"])
            self.assertIn("seed=47", table.loc[2, "failure"])
            self.assertTrue(pd.isna(table.loc[2, "mae_h"]))
            self.assertEqual(pd.read_csv(root / "pareto.csv").trial.tolist(), [1, 3])


class PairedSummaryTests(unittest.TestCase):
    def test_shared_settings_individual_epochs_sample_std_and_unmatched_anchor(self):
        seeds = SEEDS
        info = dict(device_split=dict(val=["v"], test=["x"]), feature_export_id="export")
        sample = dict(anchor_index=[2], anchor_time_h=[3.], known=[True], rul=[5.], forecast_mu=[[2.]],
                      rul_mu=[3.], rul_interval_raw=[[2., 6.]], rul_interval_calibrated=[[1., 7.]])
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root, old = Path(tmp) / "hyper", Path(tmp) / "a2c"
            shared = dict(rate_only=False, d_model=96)
            per_seed = {str(s): dict(best_epoch=i+1) for i, s in enumerate(seeds)}
            save_json(root / "selected.json", dict(trial=7, params=shared, n4=shared, per_seed=per_seed))
            for i, seed in enumerate(seeds):
                for path, variant in ((root, VARIANT), (old, "A2C")):
                    folder = path / f"seed_{seed}"
                    settings = shared if path == root else dict(rate_only=False, d_model=128)
                    save_json(folder / "A0" / "split_info.json", info)
                    save_json(folder / "config.json", dict(seed=seed, n4=settings, variant=variant, smoke=None))
                    if path == root:
                        save_json(folder / "evaluation.json", dict(seed=seed, trial=7, best_epoch=i+1))
                    for role, name, shift in (("val", "v", 2), ("test", "x", 12)):
                        (folder / role).mkdir()
                        np.savez(folder / role / f"{name}_{variant}.npz", **sample)
                        comparison([dict(seed=seed, device=name, variant=v, anchors=1, late_anchors=0,
                                         mae_h=i+shift, crps_h=3., abs_bias_h=2., picp80_calibrated=1.)
                                    for v in ("A0", "A1-S", variant)], folder / role)
            summarize_seeds(root, seeds, old)
            self.assertEqual(pd.read_csv(root / "selected_params.csv").trial.tolist(), [7])
            for role, expected in (("val", 4.), ("test", 14.)):
                summary = pd.read_csv(root / role / "summary.csv").set_index("variant")
                self.assertEqual(set(summary.index), {"A0", "A1-S", "A2C", VARIANT})
                self.assertEqual(summary.loc[VARIANT, "mae_h_mean"], expected)
                self.assertAlmostEqual(summary.loc[VARIANT, "mae_h_std"], np.sqrt(2.5))
            config = root / "seed_42" / "config.json"
            original = json.loads(config.read_text())
            save_json(config, dict(original, n4=dict(shared, d_model=128)))
            with self.assertRaisesRegex(ValueError, "inconsistent lifetime settings"):
                summarize_seeds(root, seeds, old)
            save_json(config, original)
            np.savez(old / "seed_42" / "val" / "v_A2C.npz", **dict(sample, anchor_index=[9]))
            with self.assertRaisesRegex(AssertionError, "unmatched anchor_index"):
                summarize_seeds(root, seeds, old)


if __name__ == "__main__":
    unittest.main()
