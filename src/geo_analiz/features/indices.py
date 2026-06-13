from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_CHANNEL_NAMES = ["B02", "B03", "B04", "B08", "B11", "B12", "VV", "VH", "DEM"]
DEFAULT_INDEX_NAMES = ["NDSI", "NDWI", "MNDWI", "RED_SWIR", "NIR_SWIR"]


def safe_divide(numerator: np.ndarray, denominator: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return numerator / (denominator + eps)


def normalized_difference(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return safe_divide(a - b, a + b, eps=eps)


def _get_channel(stack: np.ndarray, channel_names: list[str], name: str) -> np.ndarray:
    if name not in channel_names:
        return np.zeros(stack.shape[-2:], dtype=stack.dtype)
    return stack[channel_names.index(name)]


def append_default_indices(
    stack: np.ndarray,
    channel_names: list[str] | None = None,
    clip: float = 5.0,
) -> tuple[np.ndarray, list[str]]:
    """Append glacier/water index channels to a CHW stack."""
    channel_names = list(channel_names or DEFAULT_CHANNEL_NAMES)
    stack = np.asarray(stack, dtype=np.float32)

    green = _get_channel(stack, channel_names, "B03")
    red = _get_channel(stack, channel_names, "B04")
    nir = _get_channel(stack, channel_names, "B08")
    swir1 = _get_channel(stack, channel_names, "B11")

    indices = np.stack(
        [
            normalized_difference(green, swir1),
            normalized_difference(green, nir),
            normalized_difference(green, swir1),
            safe_divide(red, swir1),
            safe_divide(nir, swir1),
        ],
        axis=0,
    ).astype(np.float32)
    indices = np.nan_to_num(indices, nan=0.0, posinf=clip, neginf=-clip)
    indices = np.clip(indices, -clip, clip)
    return np.concatenate([stack, indices], axis=0), channel_names + DEFAULT_INDEX_NAMES


@dataclass(frozen=True)
class IndexThresholds:
    ndsi_ice: float = 0.40
    ndwi_water: float = 0.20
    mndwi_water: float = 0.15
    transition_margin: float = 0.08
    sar_water_vv_db: float = -17.0


def classify_index_baseline(
    stack: np.ndarray,
    channel_names: list[str] | None = None,
    thresholds: IndexThresholds | None = None,
) -> np.ndarray:
    """Return a rough class map: 0 ice, 1 water, 2 land, 3 transition."""
    thresholds = thresholds or IndexThresholds()
    stack_with_indices, names = append_default_indices(stack, channel_names)

    ndsi = _get_channel(stack_with_indices, names, "NDSI")
    ndwi = _get_channel(stack_with_indices, names, "NDWI")
    mndwi = _get_channel(stack_with_indices, names, "MNDWI")
    vv = _get_channel(stack_with_indices, names, "VV")

    water = (mndwi > thresholds.mndwi_water) | (ndwi > thresholds.ndwi_water)
    if np.nanmin(vv) < -1.0:
        water = water | (vv < thresholds.sar_water_vv_db)

    ice = (ndsi > thresholds.ndsi_ice) & ~water
    classes = np.full(ndsi.shape, 2, dtype=np.uint8)
    classes[water] = 1
    classes[ice] = 0

    near_water = np.abs(mndwi - thresholds.mndwi_water) <= thresholds.transition_margin
    near_ice = np.abs(ndsi - thresholds.ndsi_ice) <= thresholds.transition_margin
    classes[(near_water | near_ice) & ~water & ~ice] = 3
    return classes

