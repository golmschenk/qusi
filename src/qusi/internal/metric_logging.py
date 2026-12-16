from __future__ import annotations

from torch import Tensor
from torch.nn import Module

from torchmetrics import Metric


def update_logging_metrics(predicted_targets, targets_on_device, logging_metrics, metric_totals):
    for logging_metric_index, logging_metric in enumerate(logging_metrics):
        if isinstance(logging_metric, Metric):
            logging_metric.update(predicted_targets, targets_on_device)
        else:
            batch_metric_value = logging_metric(
                predicted_targets, targets_on_device
            ).item()
            metric_totals[logging_metric_index] += batch_metric_value


def get_cycle_metric_values(metrics: list[Module], metric_totals: Tensor, batch_count: int) -> Tensor:
    cycle_metric_values = metric_totals / batch_count
    for logging_metric_index, logging_metric in enumerate(metrics):
        if isinstance(logging_metric, Metric):
            cycle_metric_values[logging_metric_index] = logging_metric.compute()
            logging_metric.reset()
    return cycle_metric_values
