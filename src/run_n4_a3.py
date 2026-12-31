"""N4-A3 training, ablations and paired reporting. See docs/N4-A3/README.md."""
import argparse
import json
import os
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch

from retention_moe.experiments.n4_a1 import replot_experiment, run_experiment
from retention_moe.models.retnet.model import N4A3

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 44, 45, 46, 47)


def main():
    settings = json.loads((ROOT / "configs" / "n4_a3.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--seed", choices=SEEDS, type=int)
    modes.add_argument("--summarize", action="store_true", help="Pair all three formal variants with A2C")
    parser.add_argument("--variant", choices=N4A3.variants, default="full")
    parser.add_argument("--lr-scheduler", choices=("none", "plateau", "cosine"), default=settings["lr_scheduler"],
                        help="Epoch scheduler for all A3 variants (default: %(default)s)")
    parser.add_argument("--smoke", nargs="?", const="quick", choices=("quick", "all"),
                        help="Run one epoch on two windows per device or on all windows")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=10, help="Print every N epochs (0 disables)")
    parser.add_argument("--plot-only", action="store_true", help="Redraw both splits without weights")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs", help="Parent of all N4-A3* folders")
    parser.add_argument("--a2c-root", type=Path, default=ROOT / "runs" / "N4-A2C", help="Read-only baseline for summary")
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    root = output_root if args.lr_scheduler == "none" else output_root / f"lr-{args.lr_scheduler}"
    if args.summarize:
        if args.smoke or args.plot_only or args.variant != "full":
            parser.error("--summarize compares all formal variants together.")
        from retention_moe.analysis.n4_a3 import summarize_seeds
        summarize_seeds(root, SEEDS, args.a2c_root.resolve(), lr_scheduler=args.lr_scheduler)
        return

    folder = root / f"N4-{N4A3.variants[args.variant]}"
    directory = (folder / "smoke" if args.smoke else folder) / f"seed_{args.seed}"
    if args.plot_only:
        replot_experiment(ROOT, directory)
        return
    if args.log_every < 0:
        parser.error("--log-every must be nonnegative.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Choose --device cpu.")
    if directory.exists() and any(directory.iterdir()):
        parser.error(f"{directory} is not empty. Select another --output-root.")
    settings.update(aux_variant=args.variant, lr_scheduler=args.lr_scheduler)
    command = (f"python src/run_n4_a3.py --seed {args.seed} --variant {args.variant} --device {args.device} "
               f'--lr-scheduler {args.lr_scheduler} --log-every {args.log_every} --output-root "{output_root}"')
    if args.smoke:
        command += f" --smoke {args.smoke}"
    run_experiment(ROOT, directory, args.seed, args.device, args.smoke, settings, command,
                   model_class=N4A3, log_every=args.log_every)


if __name__ == "__main__":
    main()
