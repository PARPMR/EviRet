"""Device-balanced A2C summaries with optional paired, read-only A2B results."""
import json

import pandas as pd

from retention_moe.analysis.n4_a1 import write_summary
from retention_moe.analysis.n4_a2b import matched_model


def _formal_settings(folder, seed, variant):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config["smoke"] or config["seed"] != seed or config["variant"] != variant:
        raise ValueError(f"{folder}: expected a formal {variant} run for seed {seed}.")
    return config["n4"]


def summarize_seeds(root, seeds, a2b_root=None, *, rate_only=False):
    variant = "A2C-rate" if rate_only else "A2C"
    tables = {"val": [], "test": []}
    settings = None
    for seed in seeds:
        folder = root / f"seed_{seed}"
        current = _formal_settings(folder, seed, variant)
        if current["rate_only"] != rate_only:
            raise ValueError(f"{folder}: inconsistent rate_only setting.")
        previous = None
        if a2b_root is not None:
            old = a2b_root / folder.name
            previous = _formal_settings(old, seed, "A2B")
        if settings is not None and settings != (current, previous):
            raise ValueError("Lifetime settings differ across splits.")
        settings = current, previous
        for role, results in tables.items():
            table = pd.read_csv(folder / role / "comparison.csv")
            if (sorted(table.variant) != ["A0", "A1-S", variant] or not (table.seed == seed).all()
                    or "abs_bias_h" not in table):
                raise ValueError(f"Incomplete {role} comparison for seed {seed}.")
            results.append(table)
            if a2b_root is not None:
                results.append(matched_model(folder, old, role, variant, "A2B"))
    for role, results in tables.items():
        output = root / role
        output.mkdir(exist_ok=True)
        print(role)
        write_summary(results, output, display=("abs_bias_h", "picp80_calibrated", "mpiw80_calibrated_h"))
