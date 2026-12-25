"""Column order of the exported CFP-HI feature matrix."""

RETNET_FEATURE_NAMES = [
    "Von_norm",
    "VF_norm",
    "Vth_norm",
    "Rth_norm",
    "e_Von",
    "e_Rth",
    "CFP_obs",
    "HI",
    "HI_rate",
    "obs_state_residual",
    "mask_Von",
    "mask_VF",
    "mask_Vth",
    "mask_Rth",
    "age_Von",
    "age_VF",
    "age_Vth",
    "age_Rth",
    "delta_t",
    "e_VF",
    "e_Vth",
]

OBSERVATION_FEATURE_NAMES = RETNET_FEATURE_NAMES[:4] + RETNET_FEATURE_NAMES[10:19]

CHANNELS = ("Von", "VF", "Vth", "Rth")
TREND = [f"trend_{c}" for c in CHANNELS]
RESIDUAL = [f"residual_{c}" for c in CHANNELS]
DISTANCE = [f"distance_{c}" for c in CHANNELS]
FILTER_FEATURE_NAMES = (TREND + RESIDUAL + [f"e_{c}" for c in CHANNELS]
                        + RETNET_FEATURE_NAMES[6:10] + DISTANCE + OBSERVATION_FEATURE_NAMES[4:])


def cpakf_feature_names(channels):
    """Keep E01 column ordering while dropping all fields for omitted precursors."""
    channels = tuple(channels)
    if not channels or channels != tuple(c for c in CHANNELS if c in channels):
        raise ValueError(f"Invalid CPAKF precursor order: {channels}.")
    omitted = set(CHANNELS) - set(channels)
    return [name for name in FILTER_FEATURE_NAMES if name.rsplit("_", 1)[-1] not in omitted]


def target_channel_names(dataset):
    if hasattr(dataset, "target_channels"):
        return list(dataset.target_channels)
    return [CHANNELS[i] for i in dataset.target_indices]


def feature_names_for_width(width):
    if width == len(FILTER_FEATURE_NAMES):
        return FILTER_FEATURE_NAMES
    if width == len(OBSERVATION_FEATURE_NAMES):
        return OBSERVATION_FEATURE_NAMES
    return RETNET_FEATURE_NAMES[:width]
