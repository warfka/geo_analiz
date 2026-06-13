from __future__ import annotations

from typing import Any

from torch import nn

from geo_analiz.models.siamese import SiameseUNet
from geo_analiz.models.unet import UNet


def build_model(config: dict[str, Any]) -> nn.Module:
    model_config = config.get("model", config)
    name = str(model_config.get("name", "unet")).lower()
    common = {
        "in_channels": int(model_config["in_channels"]),
        "num_classes": int(model_config.get("num_classes", 4)),
        "base_channels": int(model_config.get("base_channels", 32)),
        "depth": int(model_config.get("depth", 4)),
        "dropout": float(model_config.get("dropout", 0.1)),
    }
    if name == "unet":
        return UNet(**common)
    if name == "siamese_unet":
        return SiameseUNet(**common)
    raise ValueError(f"Unknown model name: {name}")

