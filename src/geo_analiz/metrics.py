from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class MetricSummary:
    macro_iou: float
    mean_f1: float
    overall_accuracy: float
    per_class_iou: list[float]
    per_class_f1: list[float]


class ConfusionMatrix:
    def __init__(self, num_classes: int, ignore_index: int = 255) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = torch.zeros((num_classes, num_classes), dtype=torch.float64)

    @torch.no_grad()
    def update(self, logits_or_preds: torch.Tensor, target: torch.Tensor) -> None:
        if logits_or_preds.ndim == target.ndim + 1:
            pred = torch.argmax(logits_or_preds, dim=1)
        else:
            pred = logits_or_preds
        pred = pred.detach().cpu().long()
        target = target.detach().cpu().long()
        valid = target != self.ignore_index
        pred = pred[valid]
        target = target[valid]
        if pred.numel() == 0:
            return
        encoded = target * self.num_classes + pred
        bins = torch.bincount(encoded, minlength=self.num_classes**2).double()
        self.matrix += bins.reshape(self.num_classes, self.num_classes)

    def summary(self) -> MetricSummary:
        cm = self.matrix
        tp = cm.diag()
        fp = cm.sum(dim=0) - tp
        fn = cm.sum(dim=1) - tp
        denom_iou = (tp + fp + fn).clamp_min(1)
        iou = tp / denom_iou
        f1 = (2 * tp / (2 * tp + fp + fn).clamp_min(1)).nan_to_num(0)
        accuracy = tp.sum() / cm.sum().clamp_min(1)
        return MetricSummary(
            macro_iou=float(iou.mean()),
            mean_f1=float(f1.mean()),
            overall_accuracy=float(accuracy),
            per_class_iou=[float(value) for value in iou],
            per_class_f1=[float(value) for value in f1],
        )


class BinaryChangeMetrics:
    def __init__(self, ignore_index: int = 255, threshold: float = 0.5) -> None:
        self.ignore_index = ignore_index
        self.threshold = threshold
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        if target.ndim == 3:
            target = target.unsqueeze(1)
        target = target.detach().cpu()
        pred = (torch.sigmoid(logits.detach().cpu()) >= self.threshold).float()
        valid = target != self.ignore_index
        target = target[valid].float()
        pred = pred[valid].float()
        self.tp += float(((pred == 1) & (target == 1)).sum())
        self.fp += float(((pred == 1) & (target == 0)).sum())
        self.fn += float(((pred == 0) & (target == 1)).sum())
        self.tn += float(((pred == 0) & (target == 0)).sum())

    def summary(self) -> dict[str, float]:
        precision = self.tp / max(self.tp + self.fp, 1.0)
        recall = self.tp / max(self.tp + self.fn, 1.0)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        iou = self.tp / max(self.tp + self.fp + self.fn, 1.0)
        accuracy = (self.tp + self.tn) / max(self.tp + self.fp + self.fn + self.tn, 1.0)
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "overall_accuracy": accuracy,
        }

