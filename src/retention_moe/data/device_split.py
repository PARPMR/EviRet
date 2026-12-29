"""Deterministic train/validation/test partitions of physical device IDs."""

from collections.abc import Iterable

import numpy as np


def make_device_split(device_ids: Iterable[str], args) -> dict:
    """Order by device ID before shuffling so discovery order cannot affect membership."""
    ids = sorted(device_ids)
    if len(set(ids)) != len(ids) or any(not name.strip() for name in ids):
        raise ValueError("Device IDs must be unique and nonempty.")
    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if (
        not np.isclose(sum(ratios), 1.0)
        or min(ratios) < 0
        or args.train_ratio <= 0
        or args.test_ratio <= 0
    ):
        raise ValueError("Split ratios must sum to one, with positive train and test ratios.")
    min_val = int(args.val_ratio > 0)
    if len(ids) < 2 + min_val:
        raise ValueError(f"Need at least {2 + min_val} distinct devices for the requested splits.")
    if not args.no_shuffle_split:
        np.random.default_rng(args.seed).shuffle(ids)

    n = len(ids)
    n_train = min(max(1, round(n * ratios[0])), n - min_val - 1)
    n_val = min(max(min_val, round(n * ratios[1])), n - n_train - 1)
    count = getattr(args, "calibration_devices", 0)
    if not 0 <= count < n_train:
        raise ValueError("calibration_devices must leave at least one training device")
    return {
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "shuffle": not args.no_shuffle_split,
        **({"calibration": ids[n_train - count:n_train]} if count else {}),
        "train": ids[:n_train - count],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }
