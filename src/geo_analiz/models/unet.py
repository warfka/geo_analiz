from __future__ import annotations

import torch
from torch import nn

from geo_analiz.models.blocks import DoubleConv, Down, OutConv, Up


class UNet(nn.Module):
    """Compact U-Net baseline for multispectral/SAR semantic segmentation."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        base_channels: int = 32,
        depth: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("UNet depth must be at least 2.")

        channels = [base_channels * (2**idx) for idx in range(depth + 1)]
        self.inc = DoubleConv(in_channels, channels[0], dropout=dropout)
        self.downs = nn.ModuleList(
            [Down(channels[idx], channels[idx + 1], dropout=dropout) for idx in range(depth)]
        )
        self.ups = nn.ModuleList()
        decoder_channels = channels[-1]
        for skip_channels in reversed(channels[:-1]):
            self.ups.append(Up(decoder_channels, skip_channels, skip_channels, dropout=dropout))
            decoder_channels = skip_channels
        self.outc = OutConv(channels[0], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))

        x = skips[-1]
        for up, skip in zip(self.ups, reversed(skips[:-1]), strict=False):
            x = up(x, skip)
        return self.outc(x)

