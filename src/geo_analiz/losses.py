from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, ignore_index: int = 255, smooth: float = 1.0) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        valid = target != self.ignore_index
        safe_target = target.masked_fill(~valid, 0)
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(safe_target, num_classes=num_classes).permute(0, 3, 1, 2).float()
        valid = valid.unsqueeze(1)
        probs = probs * valid
        one_hot = one_hot * valid
        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dims)
        denominator = torch.sum(probs + one_hot, dims)
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)
        return 1 - dice.mean()


class SegmentationLoss(nn.Module):
    def __init__(
        self,
        class_weights: list[float] | None = None,
        ignore_index: int = 255,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.dice = DiceLoss(ignore_index=ignore_index)
        if class_weights is None:
            self.register_buffer("class_weights", None)
        else:
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        class_weights = self.class_weights
        if class_weights is not None:
            class_weights = class_weights.to(logits.device)
        ce = F.cross_entropy(
            logits,
            target,
            weight=class_weights,
            ignore_index=self.ignore_index,
        )
        dice = self.dice(logits, target)
        return self.ce_weight * ce + self.dice_weight * dice


class BinaryDiceLoss(nn.Module):
    def __init__(self, ignore_index: int = 255, smooth: float = 1.0) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim == 3:
            target = target.unsqueeze(1)
        valid = target != self.ignore_index
        target = target.masked_fill(~valid, 0).float()
        probs = torch.sigmoid(logits)
        probs = probs * valid
        target = target * valid
        intersection = torch.sum(probs * target)
        denominator = torch.sum(probs + target)
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)
        return 1 - dice


class ChangeDetectionLoss(nn.Module):
    def __init__(
        self,
        positive_weight: float | None = None,
        ignore_index: int = 255,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.dice = BinaryDiceLoss(ignore_index=ignore_index)
        if positive_weight is None:
            self.register_buffer("positive_weight", None)
        else:
            self.register_buffer("positive_weight", torch.tensor([positive_weight], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim == 3:
            target = target.unsqueeze(1)
        valid = target != self.ignore_index
        safe_target = target.masked_fill(~valid, 0).float()
        pos_weight = self.positive_weight
        if pos_weight is not None:
            pos_weight = pos_weight.to(logits.device)
        bce = F.binary_cross_entropy_with_logits(
            logits,
            safe_target,
            pos_weight=pos_weight,
            reduction="none",
        )
        bce = (bce * valid).sum() / valid.sum().clamp_min(1)
        return self.bce_weight * bce + self.dice_weight * self.dice(logits, target)

