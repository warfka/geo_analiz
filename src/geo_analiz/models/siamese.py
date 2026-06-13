from __future__ import annotations

import torch
from torch import nn

from geo_analiz.models.blocks import DoubleConv, Down, OutConv, Up


class SiameseUNet(nn.Module):
    """Two-date Siamese U-Net for binary or multiclass change detection."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("SiameseUNet depth must be at least 2.")
        self.channels = [base_channels * (2**idx) for idx in range(depth + 1)]
        self.inc = DoubleConv(in_channels, self.channels[0], dropout=dropout)
        self.downs = nn.ModuleList(
            [Down(self.channels[idx], self.channels[idx + 1], dropout=dropout) for idx in range(depth)]
        )
        self.ups = nn.ModuleList()
        decoder_channels = self.channels[-1] * 3
        for skip_channels in reversed(self.channels[:-1]):
            fused_skip = skip_channels * 3
            self.ups.append(Up(decoder_channels, fused_skip, skip_channels, dropout=dropout))
            decoder_channels = skip_channels
        self.outc = OutConv(self.channels[0], num_classes)

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = [self.inc(x)]
        for down in self.downs:
            features.append(down(features[-1]))
        return features

    @staticmethod
    def fuse(early: torch.Tensor, late: torch.Tensor) -> torch.Tensor:
        return torch.cat([early, late, torch.abs(late - early)], dim=1)

    def forward(self, early: torch.Tensor, late: torch.Tensor) -> torch.Tensor:
        early_features = self.encode(early)
        late_features = self.encode(late)
        fused_features = [
            self.fuse(early_feature, late_feature)
            for early_feature, late_feature in zip(early_features, late_features, strict=True)
        ]

        x = fused_features[-1]
        for up, skip in zip(self.ups, reversed(fused_features[:-1]), strict=False):
            x = up(x, skip)
        return self.outc(x)

