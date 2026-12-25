"""Draw diagnostics from saved RetNet validation windows."""

from retention_moe.analysis.interval_calibration import quantile_indices
from retention_moe.visualization.lifetime import (
    plot_forecast_examples,
    plot_forecast_examples_raw,
    plot_rul_scatter_plus,
)
from retention_moe.visualization.rul_intervals import plot_rul_intervals


def plot_validation_predictions(preds, output, max_examples, *, max_devices=16):
    if max_examples > 0:
        channels = tuple(preds["trajectory_channels"])
        plot_forecast_examples(preds, output, max_examples=max_examples, dpi=300)
        plot_forecast_examples_raw(
            preds, output, max_examples=max_examples, channel_names=channels, dpi=300,
        )
    plot_rul_scatter_plus(preds, output, max_devices=max_devices, max_points_per_device=100, dpi=300)
    indices = quantile_indices(preds["rul_quantile_levels"])
    if indices is not None:
        intervals = dict(preds, rul_interval_raw=preds["rul_quantiles"][:, indices])
        plot_rul_intervals(intervals, output, {"raw": {}}, max_devices=max_devices, dpi=300)
