"""Independent N4-A1 entry point. See docs/N4-A1/README.md."""
import argparse
import json
import os
from pathlib import Path

# Windows Conda can load separate OpenMP runtimes for NumPy MKL and PyTorch.
# Select serial MKL for the small statistical fits in this process only.
if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch

from retention_moe.analysis.n4_a1 import summarize_seeds
from retention_moe.experiments.n4_a1 import replot_experiment, run_experiment

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 44, 45, 46, 47)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--seed", choices=SEEDS, type=int)
    modes.add_argument("--summarize", action="store_true", help="Combine five completed formal runs")
    parser.add_argument("--smoke", nargs="?", const="quick", choices=("quick", "all"),
                        help="One epoch on two windows per device (quick), or all windows (all)")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--plot-only", action="store_true", help="Redraw a completed seed without weights")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / "N4-A1")
    args = parser.parse_args()
    root = args.output_root.resolve()
    if args.summarize:
        if args.smoke or args.plot_only:
            parser.error("--smoke and --plot-only require --seed.")
        summarize_seeds(root, SEEDS)
        return
    directory = (root / "smoke" if args.smoke else root) / f"seed_{args.seed}"
    if args.plot_only:
        replot_experiment(ROOT, directory)
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Choose --device cpu.")
    if directory.exists() and any(directory.iterdir()):
        parser.error(f"{directory} is not empty. Select another --output-root.")
    settings = json.loads((ROOT / "configs" / "n4_a1.json").read_text(encoding="utf-8"))
    command = f'python src/run_n4_a1.py --seed {args.seed} --device {args.device} --output-root "{root}"'
    if args.smoke:
        command += f" --smoke {args.smoke}"
    run_experiment(ROOT, directory, args.seed, args.device, args.smoke, settings, command)


if __name__ == "__main__":
    main()
