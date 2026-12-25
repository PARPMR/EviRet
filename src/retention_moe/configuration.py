"""Read experiment defaults and validate JSON overrides against CLI argument types."""

import argparse
import json
from math import isfinite
from pathlib import Path

LIFETIME_MODELS = ("dlinear", "retnet", "patchtst", "timemixer", "itransformer", "autoformer")
WEIBULL_STABILIZATION_DEFAULTS = {
    "rul_post_correction_softplus": False,
    "rul_post_correction_softplus_h": 10.0,
    "weibull_scale_floor_h": 0.0,
}


FHMR_OPTIMIZATION_DEFAULTS = {
    "fhmr_residual_fusion": "base",
    "weibull_crps_beta": 0.0,
    "weibull_crps_quantiles": 128,
}


def validate_fhmr_optimization(args):
    fusion = getattr(args, "fhmr_residual_fusion", "base")
    beta = getattr(args, "weibull_crps_beta", 0.0)
    points = getattr(args, "weibull_crps_quantiles", 128)
    if fusion not in ("base", "full", "adaptive") or not isfinite(beta) or beta < 0:
        raise ValueError("Invalid residual FHMR fusion or Weibull CRPS coefficient.")
    if type(points) is not int or points < 2:
        raise ValueError("Weibull CRPS needs at least two midpoint quantiles.")
    if fusion != "base" and not (
        args.architecture == "task_grouped" and args.fhmr_enabled and args.fhmr_residual
        and args.lifetime_source == "encoder" and not getattr(args, "cross_attention", False)
    ):
        raise ValueError("Full-dominant and adaptive fusion require the independent residual FHMR encoder.")
    if fusion == "adaptive" and getattr(args, "fhmr_min_residual_ratio", 0.0):
        raise ValueError("Adaptive FHMR does not use a residual norm floor.")
    if beta and not (
        args.architecture == "task_grouped" and args.rul_method == "weibull"
        and args.weibull_components == 1 and args.lifetime_decoupled and args.dynamic_lifetime
        and args.rul_point_target == "dl_eol" and args.taskwise_training
        and args.independent_task_optimization and args.device_balanced_lifetime_loss
        and args.weibull_cumhaz_cap > 0 and args.rul_loss_scale_h > 0
    ):
        raise ValueError("Weibull CRPS requires the device-balanced single-Weibull P6 training path.")


def validate_weibull_stabilization(args):
    softplus = getattr(args, "rul_post_correction_softplus", False)
    tau = getattr(args, "rul_post_correction_softplus_h", 10.0)
    floor = getattr(args, "weibull_scale_floor_h", 0.0)
    if not isfinite(tau) or tau <= 0 or not isfinite(floor) or floor < 0:
        raise ValueError("Expected a positive finite post-correction Softplus time and a nonnegative finite scale floor.")
    if (softplus or floor) and not (
        args.model_module == "RetNet_Prob" and args.architecture == "task_grouped"
        and args.rul_method == "weibull" and args.weibull_components == 1
        and args.dynamic_lifetime and args.lifetime_decoupled and not args.lifetime_softplus
        and args.rul_point_target == "dl_eol" and args.taskwise_training
        and args.independent_task_optimization
    ):
        raise ValueError("Weibull stabilization requires single-Weibull task-grouped C5/P6 without legacy Softplus.")


WINDOW_SPLITS = ("train", "val", "calibration", "test")


def fhmr_residual_floor(args):
    floor = getattr(args, "fhmr_min_residual_ratio", 0.0)
    if not isfinite(floor) or floor < 0:
        raise ValueError("fhmr_min_residual_ratio must be finite and nonnegative.")
    if floor > 0:
        if not (getattr(args, "fhmr_enabled", False) and getattr(args, "fhmr_residual", False)):
            raise ValueError("A positive fhmr_min_residual_ratio requires residual FHMR.")
        initial = getattr(args, "fhmr_gamma_init", 0.01)
        if not isfinite(initial) or initial < floor:
            raise ValueError("fhmr_gamma_init must be finite and at least fhmr_min_residual_ratio.")
    return float(floor)


def window_stride(settings, split):
    """Resolve a split's stride, falling back to the legacy shared stride."""
    key = f"{split}_stride"
    stride = settings.get(key)
    if stride is None:
        return max(1, int(settings["stride"]))
    if type(stride) is not int or stride < 1:
        raise ValueError(f"{key} must be a positive integer.")
    return stride


def config_directory() -> Path:
    # The editable checkout and installed wheel share the same JSON files.
    bundled = Path(__file__).resolve().parent / "configs"
    if bundled.is_dir():
        return bundled
    return Path(__file__).resolve().parents[2] / "configs"


def read_config(path: Path) -> dict:
    if not path.is_file() and path.parent.resolve() == config_directory() / "experiments":
        # Saved commands can still use the former flat path for a unique preset.
        matches = [folder / path.name for folder in path.parent.iterdir()
                   if folder.is_dir() and (folder / path.name).is_file()]
        if len(matches) > 1:
            raise ValueError(f"{path} is ambiguous. Include the experiment subdirectory.")
        if matches:
            path = matches[0]
    with path.open(encoding="utf-8-sig") as stream:
        values = json.load(stream)
    if not isinstance(values, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return values


def _read_profile(path: Path) -> dict:
    sections = read_config(path)
    if sections.keys() != {"model", "training"} or not all(
        isinstance(section, dict) for section in sections.values()
    ):
        raise ValueError(f"{path} must contain model and training objects.")
    return sections


def _read_override(path: Path) -> dict:
    try:
        values = read_config(path)
    except FileNotFoundError:
        # Preserve explicit CLI overlays that referenced a single old section.
        section = {"models": "model", "training": "training"}.get(path.parent.name)
        directory = config_directory()
        if section is None or path.parent.parent.resolve() != directory:
            raise
        combined = directory / "profiles" / path.name
        if not combined.is_file():
            raise
        return _read_profile(combined)[section]
    if values.keys() == {"model", "training"} and all(
        isinstance(section, dict) for section in values.values()
    ):
        return values["model"] | values["training"]
    return values


def defaults_for(profile: str) -> dict:
    directory = config_directory()
    if profile == "preprocess":
        files = ["datasets/aggregation", "training/cfp_hi"]
    else:
        files = ["datasets/hi_features", "training/runtime"]
        if profile in LIFETIME_MODELS:
            files.append("training/lifetime")
    values = {}
    for name in ["datasets/device_split", *files]:
        values.update(read_config(directory / f"{name}.json"))
    sections = _read_profile(directory / "profiles" / f"{profile}.json")
    return values | sections["model"] | sections["training"]


def validate(values, actions, nullable, source):
    for key, value in values.items():
        if key not in actions:
            raise ValueError(f"{source}: unknown setting {key!r} for this profile")
        if value is None and key in nullable:
            continue
        action = actions[key]
        expected = action.type or bool
        if action.nargs == "+":
            if not isinstance(value, list) or not value:
                raise ValueError(f"{source}: {key} requires a nonempty list")
            items = value
        else:
            items = [value]
        for item in items:
            types = (float, int) if expected is float else (expected,)
            if type(item) not in types:
                raise ValueError(f"{source}: {key} expects {expected.__name__}, got {item!r}")
            if action.choices and item not in action.choices:
                raise ValueError(f"{source}: {key} must be one of {action.choices}")


def resolve(parser, actions, defaults, argv):
    parsed = vars(parser.parse_args(argv))
    paths = parsed.pop("config", [])
    show = parsed.pop("show_config", False)
    values = defaults.copy()
    nullable = (
        "export_max_devices",
        "max_export_devices",
        "model_input_indices",
        "pred_len_output_root",
        "pred_lens",
        "time_norm_h",
        *(f"{split}_stride" for split in WINDOW_SPLITS),
        "timesfm_attn_implementation",
        "timesfm_device_map",
        "timesfm_forecast_context_len",
        "timesfm_horizon_len",
        "timesfm_window_size",
    )
    try:
        validate(values, actions, nullable, "default configuration")
        for path in paths:
            overrides = _read_override(path)
            validate(overrides, actions, nullable, path)
            values.update(overrides)
        values.update(parsed)
        if "stride" in values:
            for split in WINDOW_SPLITS:
                window_stride(values, split)
        for key in ("feature_dir", "output_dir", "cross_attention_baseline_dir"):
            if key in values:
                values[key] = values[key].replace("{seed}", str(values["seed"]))
        if "rul_quantiles" in values:
            values["rul_quantiles_tuple"] = tuple(
                float(x.strip()) for x in values["rul_quantiles"].split(",") if x.strip()
            )
        if "temporal_mark_order" in values:
            values["temporal_mark_order"] = [
                x.strip() for x in values["temporal_mark_order"].split(",") if x.strip()
            ]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return argparse.Namespace(**values), show
