"""N4-A2C conditional Gamma rate and scale correction. See docs/N4-A2C/README.md."""
import argparse
import json
import os
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch

from retention_moe.analysis.n4_a2c import summarize_seeds
from retention_moe.experiments.n4_a1 import replot_experiment, run_experiment
from retention_moe.models.retnet.model import N4A2C

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 44, 45, 46, 47)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--seed", choices=SEEDS, type=int)
    modes.add_argument("--summarize", action="store_true", help="Combine five formal runs by split")
    parser.add_argument("--a2b-root", type=Path, help="Include matched A2B results when summarizing")
    parser.add_argument("--smoke", nargs="?", const="quick", choices=("quick", "all"),
                        help="Run one epoch on two windows per device or on all windows")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rate-only", action="store_true", help="Fix c=0 for A2C-rate")
    parser.add_argument("--log-every", type=int, default=10, help="Print epoch metrics every N epochs (0 disables)")
    parser.add_argument("--plot-only", action="store_true", help="Redraw both splits without weights")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if args.log_every < 0:
        parser.error("--log-every must be nonnegative.")
    settings = json.loads((ROOT / "configs" / "n4_a2c.json").read_text(encoding="utf-8"))
    if args.rate_only:
        settings["rate_only"] = True
    folder = "N4-A2C-rate" if settings["rate_only"] else "N4-A2C"
    root = (args.output_root or ROOT / "runs" / folder).resolve()
    if args.summarize:
        if args.smoke or args.plot_only:
            parser.error("--smoke and --plot-only require --seed.")
        summarize_seeds(root, SEEDS, args.a2b_root, rate_only=settings["rate_only"])
        return
    if args.a2b_root:
        parser.error("--a2b-root is only used with --summarize.")
    directory = (root / "smoke" if args.smoke else root) / f"seed_{args.seed}"
    if args.plot_only:
        replot_experiment(ROOT, directory)
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Choose --device cpu.")
    if directory.exists() and any(directory.iterdir()):
        parser.error(f"{directory} is not empty. Select another --output-root.")
    command = f'python src/run_n4_a2c.py --seed {args.seed} --device {args.device} --output-root "{root}"'
    if args.smoke:
        command += f" --smoke {args.smoke}"
    if settings["rate_only"]:
        command += " --rate-only"
    command += f" --log-every {args.log_every}"
    run_experiment(ROOT, directory, args.seed, args.device, args.smoke, settings, command,
                   model_class=N4A2C, log_every=args.log_every)


if __name__ == "__main__":
    main()
