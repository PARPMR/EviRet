"""Run the EviRet N3-A3 forecasting model from archived CFP-HI features."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from retention_moe.models.retnet.adaptation import TimeIndexFusion
from retention_moe.experiments.exp_retnet import ExpRetNet
from retention_moe.training.optimization import load_forecast_weights

ROOT = Path(__file__).resolve().parents[1]


def run(mode, seed, device, output=None):
    name = f"seed_{seed}"
    args = json.loads((ROOT / "configs" / f"{name}.json").read_text())
    target = Path(output) if output else ROOT / "runs" / mode / name
    if mode == "train" and target.exists() and any(target.iterdir()):
        raise FileExistsError("Select an empty --output for training")
    args.update(feature_dir=str(ROOT / args["feature_dir"]), output_dir=str(target.resolve()),
                device=device, train=mode == "train", use_tqdm=False)
    exp = ExpRetNet(SimpleNamespace(**args))
    if mode == "train":
        exp.train(search_only=True, record_task_weights=True)
        return
    load_forecast_weights(exp, ROOT / "weights" / f"{name}.pt")
    exp.model.eval()
    saved = torch.load(ROOT / "weights" / f"{name}_time.pt", map_location="cpu", weights_only=True)
    if saved["feature_export_id"] != exp.split_info["feature_export_id"]:
        raise ValueError("Time-index feature mismatch")
    cfg = saved["settings"]
    fusion = TimeIndexFusion(cfg["basis_width"], saved["state_dict"]["gate"].numel(), cfg["ridge"])
    fusion.load_state_dict(saved["state_dict"])
    fusion.to(exp.device).eval()
    loader = exp.test_loader
    if mode == "check":
        loader = torch.utils.data.DataLoader(loader.dataset, batch_size=2, sampler=[0, 1])
    with torch.no_grad():
        pred = exp.collect_predictions(loader, trajectory_fusion=fusion)
    if mode == "predict":
        np.savez_compressed(target / "predictions.npz", **pred)
        return
    with np.load(ROOT / "reference" / name / "adapted.npz") as ref:
        for key in ("anchor_index", "forecast_mu", "rul_mu", "rul_quantiles"):
            actual = pred[key]
            expected = ref[key][:len(actual)]
            print(name, key, actual.shape, np.max(np.abs(actual - expected)), flush=True)
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4, equal_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "predict", "train"])
    parser.add_argument("--seed", type=int, default=42, choices=[42,44,45,46,47])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    run(**vars(parser.parse_args()))
