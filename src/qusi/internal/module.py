from __future__ import annotations

import copy
from typing import Any, cast

import torch
from lightning import LightningModule
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch import Tensor, tensor
from torch.nn import Module, BCELoss, ModuleList
from torch.optim import Optimizer, AdamW
from torchmetrics import Metric
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC
from typing_extensions import Self

from qusi.internal.logging import get_metric_name


class MetricGroup(Module):
    def __init__(self, loss_metric: Module, state_based_logging_metrics: ModuleList,
                 functional_logging_metrics: ModuleList):
        super().__init__()
        self.loss_metric: Module = loss_metric
        self.state_based_logging_metrics: ModuleList = state_based_logging_metrics
        self.functional_logging_metrics: ModuleList = functional_logging_metrics

    @classmethod
    def new(
            cls,
            loss_metric: Module,
            state_based_logging_metrics: ModuleList,
            functional_logging_metrics: ModuleList
    ) -> Self:
        loss_metric_: Module = copy.deepcopy(loss_metric)
        state_based_logging_metrics_: ModuleList = copy.deepcopy(state_based_logging_metrics)
        functional_logging_metrics_: ModuleList = copy.deepcopy(functional_logging_metrics)
        instance = cls(loss_metric=loss_metric_, state_based_logging_metrics=state_based_logging_metrics_,
                       functional_logging_metrics=functional_logging_metrics_)
        return instance


class QusiLightningModule(LightningModule):
    @classmethod
    def new(
            cls,
            model: Module,
            optimizer: Optimizer | None = None,
            loss_metric: Module | None = None,
            logging_metrics: list[Module] | None = None,
    ) -> Self:
        if optimizer is None:
            optimizer = AdamW(model.parameters())
        if loss_metric is None:
            loss_metric = BCELoss()
        if logging_metrics is None:
            logging_metrics = [BinaryAccuracy(), BinaryAUROC()]
        state_based_logging_metrics: ModuleList = ModuleList()
        functional_logging_metrics: ModuleList = ModuleList()
        for logging_metric in logging_metrics:
            if isinstance(logging_metric, Metric):
                state_based_logging_metrics.append(logging_metric)
            else:
                functional_logging_metrics.append(logging_metric)
        train_metric_group = MetricGroup.new(loss_metric, state_based_logging_metrics, functional_logging_metrics)
        validation_metric_group = MetricGroup.new(loss_metric, state_based_logging_metrics, functional_logging_metrics)
        instance = cls(model=model, optimizer=optimizer, train_metric_group=train_metric_group,
                       validation_metric_groups=ModuleList([validation_metric_group]))
        return instance

    def __init__(
            self,
            model: Module,
            optimizer: Optimizer,
            train_metric_group: MetricGroup,
            validation_metric_groups: ModuleList,
    ):
        super().__init__()
        self.model: Module = model
        self._optimizer: Optimizer = optimizer
        self.train_metric_group: MetricGroup = train_metric_group
        self.validation_metric_groups: ModuleList[MetricGroup] = validation_metric_groups
        # Lightning requires tensors are registered to be automatically moved between devices.
        # Then we assign it to itself to force IDE resolution.
        # `cycle` is incremented and logged during the train epoch start, so it needs to start at -1.
        self.register_buffer('cycle', tensor(-1, dtype=torch.int64))
        self.cycle: Tensor = self.cycle

    def forward(self, inputs: Any) -> Any:
        return self.model(inputs)

    def on_train_epoch_start(self) -> None:
        # Due to Lightning's inconsistent step ordering, performing this during the train epoch start gives the most
        # consistent results.
        self.cycle += 1

    def training_step(self, batch: tuple[Any, Any], batch_index: int) -> STEP_OUTPUT:
        return self.compute_loss_and_metrics(batch, self.train_metric_group)

    def compute_loss_and_metrics(self, batch: tuple[Any, Any], metric_group: MetricGroup,
                                 logging_name_prefix: str = ''):
        inputs, target = batch
        predicted = self(inputs)
        loss = metric_group.loss_metric(predicted, target)
        self.log(logging_name_prefix + 'loss', loss.detach(), on_step=False, on_epoch=True,
                 sync_dist=True, prog_bar=True)
        for state_based_logging_metric in metric_group.state_based_logging_metrics:
            state_based_logging_metric(predicted, target)
        for metric in metric_group.functional_logging_metrics:
            self.log(logging_name_prefix + get_metric_name(metric), metric(predicted, target),
                     on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def on_train_epoch_end(self) -> None:
        self.log_loss_and_metrics(self.train_metric_group, logging_name_prefix='')

    def log_loss_and_metrics(self, metric_group: MetricGroup, logging_name_prefix: str = ''):
        self.log(name='cycle', value=self.cycle, reduce_fx=torch.max, rank_zero_only=True, on_step=False, on_epoch=True)
        metric: Metric
        for metric in metric_group.state_based_logging_metrics:
            state_based_logging_metric = metric
            state_based_logging_metric_name = get_metric_name(state_based_logging_metric)
            self.log(name=logging_name_prefix + state_based_logging_metric_name,
                     value=state_based_logging_metric.compute(), sync_dist=True, on_step=False, on_epoch=True)
            state_based_logging_metric.reset()

    def validation_step(self, batch: tuple[Any, Any], batch_index: int) -> STEP_OUTPUT:
        metric_group = cast(MetricGroup, self.validation_metric_groups[0])
        return self.compute_loss_and_metrics(batch, metric_group, logging_name_prefix='val_')

    def on_validation_epoch_end(self) -> None:
        metric_group = cast(MetricGroup, self.validation_metric_groups[0])
        self.log_loss_and_metrics(metric_group, logging_name_prefix='val_')

    def configure_optimizers(self):
        return self._optimizer

    def configure_gradient_clipping(
            self,
            optimizer: Optimizer,
            gradient_clip_val: float | None = None,
            gradient_clip_algorithm: str | None = None,
    ) -> None:
        if gradient_clip_algorithm == 'local_norm':
            if not isinstance(gradient_clip_val, (int, float)):
                raise ValueError(f'`gradient_clip_val` must be a number when `gradient_clip_algorithm` is '
                                 f'`local_norm`. Found `{gradient_clip_val}`')
            for parameter in self.model.parameters():
                torch.nn.utils.clip_grad_norm_(parameter, max_norm=gradient_clip_val)
        else:
            super().configure_gradient_clipping(optimizer=optimizer, gradient_clip_val=gradient_clip_val,
                                                gradient_clip_algorithm=gradient_clip_algorithm)
