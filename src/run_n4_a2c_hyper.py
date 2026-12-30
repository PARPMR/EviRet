"""Tune one N4-A2C configuration across five splits. See docs/N4-A2C-HYPER/README.md."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("MPLBACKEND", "Agg")

import torch
from filelock import FileLock

from retention_moe.analysis.n4_a2c_hyper import summarize_seeds
from retention_moe.experiments.n4_a1 import run_experiment
from retention_moe.experiments.n4_a2c_hyper import clean_weights, search, search_plan
from retention_moe.models.retnet.model import N4A2C
from retention_moe.training.optimization import save_json
from run_n4_a2c import ROOT, SEEDS


def run_joint(args, directory):
    command = subprocess.list2cmdline(["python", *sys.argv])
    plan = search_plan(ROOT, SEEDS, args.smoke)
    record = directory / "search.json"
    selected = directory / "selected.json"
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8")) != plan:
            raise ValueError("Search settings or feature export changed. Use a new --output-root.")
    elif args.evaluate or any(p.name != "smoke" for p in directory.iterdir()):
        raise ValueError(f"{directory}: use a new --output-root for a joint study. Existing runs are kept.")
    else:
        save_json(record, plan)
        (directory / "search_command.txt").write_text(command + "\n", encoding="utf-8")

    if selected.exists():
        choice = json.loads(selected.read_text(encoding="utf-8"))
        clean_weights(directory, set())
        print(f"Joint study complete. Selected trial={choice['trial']}.", flush=True)
    elif args.evaluate:
        raise ValueError("Finish the joint search before evaluating the selected models.")
    else:
        choice = search(ROOT, directory, plan, args.device, args.log_every, args.max_trials)
    if choice is None or args.search_only:
        return
    for split in plan["splits"]:
        seed = split["seed"]
        if args.seed is not None and args.seed != seed:
            continue
        folder = directory / f"seed_{seed}"
        marker = folder / "evaluation.json"
        if marker.exists() and not args.evaluate:
            print(f"seed={seed} evaluation already complete.", flush=True)
            continue
        marker.unlink(missing_ok=True)
        result = dict(seed=seed, trial=choice["trial"], best_epoch=choice["per_seed"][str(seed)]["best_epoch"])
        run_experiment(ROOT, folder, seed, args.device, "quick" if args.smoke else None,
                       choice["n4"], command, model_class=N4A2C, selected=dict(result, variant=choice["variant"]))
        save_json(marker, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--search-only", action="store_true", help="Defer CQR, val and test plots")
    phases.add_argument("--evaluate", action="store_true", help="Evaluate the locked joint trial")
    phases.add_argument("--summarize", action="store_true", help="Compare all five formal runs with A2C")
    parser.add_argument("--seed", choices=SEEDS, type=int, help="Only for --evaluate or --smoke")
    parser.add_argument("--max-trials", type=int, help="Limit new joint trials for this invocation only")
    parser.add_argument("--log-every", type=int, default=0, help="Log every N training epochs (default off)")
    parser.add_argument("--smoke", action="store_true", help="Seed 42 only, two one-epoch quick trials")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / "N4-A2C-HYPER")
    parser.add_argument("--a2c-root", type=Path, default=ROOT / "runs" / "N4-A2C")
    args = parser.parse_args()
    root = args.output_root.resolve()
    if args.summarize:
        if args.smoke or args.seed is not None or args.max_trials is not None:
            parser.error("--summarize requires the five formal runs.")
        summarize_seeds(root, SEEDS, args.a2c_root.resolve())
        return
    if args.smoke and args.seed not in (None, 42):
        parser.error("--smoke uses seed 42 only.")
    if args.seed is not None and not (args.evaluate or args.smoke):
        parser.error("The joint search always trains all five splits. Omit --seed.")
    if args.log_every < 0 or (args.max_trials is not None and (args.max_trials < 1 or args.evaluate)):
        parser.error("Use --log-every >= 0 and --max-trials >= 1 (search only).")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Choose --device cpu.")
    directory = root / "smoke" if args.smoke else root
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory.with_name(directory.name + ".lock"), timeout=0):
        run_joint(args, directory)


if __name__ == "__main__":
    main()
