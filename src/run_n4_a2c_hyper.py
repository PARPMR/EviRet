"""N4-A2C multi-objective search and locked evaluation. See docs/N4-A2C-HYPER/README.md."""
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


def run_seed(args, directory):
    command = subprocess.list2cmdline(["python", *sys.argv])
    plan = search_plan(ROOT, args.seed, args.smoke)
    record = directory / "search.json"
    selected = directory / "selected.json"
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8")) != plan:
            raise ValueError("Search settings or feature export changed. Use a new --output-root.")
    elif args.evaluate or any(directory.iterdir()):
        raise ValueError(f"{directory}: expected an existing search or an empty output directory.")
    else:
        save_json(record, plan)
        (directory / "search_command.txt").write_text(command + "\n", encoding="utf-8")

    if selected.exists():
        choice = json.loads(selected.read_text(encoding="utf-8"))
        clean_weights(directory, set())
        if not args.evaluate and (directory / "evaluation.json").exists():
            print(f"{directory}: search and evaluation already complete.")
            return
    elif args.evaluate:
        raise ValueError("Finish the search before evaluating the selected model.")
    else:
        choice = search(ROOT, directory, plan, args.device, args.log_every, args.max_trials)
    if choice is None or args.search_only:
        return
    (directory / "evaluation.json").unlink(missing_ok=True)
    run_experiment(ROOT, directory, args.seed, args.device, "quick" if args.smoke else None,
                   choice["n4"], command, model_class=N4A2C, selected=choice)
    save_json(directory / "evaluation.json", dict(seed=args.seed, trial=choice["trial"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--seed", choices=SEEDS, type=int)
    modes.add_argument("--summarize", action="store_true", help="Compare all five formal runs with A2C")
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--search-only", action="store_true", help="Defer CQR, val and test plots")
    phases.add_argument("--evaluate", action="store_true", help="Evaluate only the locked checkpoint")
    parser.add_argument("--max-trials", type=int, help="Limit new trials for this invocation only")
    parser.add_argument("--log-every", type=int, default=0, help="Log every N training epochs (default off)")
    parser.add_argument("--smoke", action="store_true", help="Seed 42 only, two one-epoch quick trials")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / "N4-A2C-HYPER")
    parser.add_argument("--a2c-root", type=Path, default=ROOT / "runs" / "N4-A2C")
    args = parser.parse_args()
    root = args.output_root.resolve()
    if args.summarize:
        if args.smoke or args.search_only or args.evaluate or args.max_trials is not None:
            parser.error("Search and evaluation options require --seed.")
        summarize_seeds(root, SEEDS, args.a2c_root.resolve())
        return
    if args.smoke and args.seed != 42:
        parser.error("--smoke requires --seed 42.")
    if args.log_every < 0 or (args.max_trials is not None and (args.max_trials < 1 or args.evaluate)):
        parser.error("Use --log-every >= 0 and --max-trials >= 1 (search only).")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Choose --device cpu.")
    directory = (root / "smoke" if args.smoke else root) / f"seed_{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory.with_suffix(".lock"), timeout=0):
        run_seed(args, directory)


if __name__ == "__main__":
    main()
