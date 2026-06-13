from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def read_array(path: str | Path, return_profile: bool = False) -> np.ndarray | tuple[np.ndarray, dict]:
    """Read a CHW array from .npy/.npz or a raster readable by rasterio."""
    path = Path(path)
    suffix = path.suffix.lower()
    profile: dict[str, Any] = {}

    if suffix == ".npy":
        array = np.load(path)
    elif suffix == ".npz":
        data = np.load(path)
        key = "image" if "image" in data else data.files[0]
        array = data[key]
    else:
        try:
            import rasterio
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("rasterio is required to read GeoTIFF files.") from exc

        with rasterio.open(path) as dataset:
            array = dataset.read()
            profile = dataset.profile.copy()
            profile["transform"] = dataset.transform
            profile["crs"] = dataset.crs

    array = np.asarray(array)
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim != 3:
        raise ValueError(f"Expected 2D or 3D array at {path}, got shape {array.shape}.")

    if return_profile:
        return array, profile
    return array


def write_array(path: str | Path, array: np.ndarray, profile: dict | None = None) -> None:
    """Write a HW or CHW array to .npy or GeoTIFF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    array = np.asarray(array)

    if suffix == ".npy":
        np.save(path, array)
        return

    if array.ndim == 2:
        write_array_data = array[None, ...]
    elif array.ndim == 3:
        write_array_data = array
    else:
        raise ValueError(f"Expected 2D or 3D output array, got shape {array.shape}.")

    try:
        import rasterio
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("rasterio is required to write GeoTIFF files.") from exc

    count, height, width = write_array_data.shape
    out_profile = dict(profile or {})
    out_profile.update(
        {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": count,
            "dtype": str(write_array_data.dtype),
            "compress": out_profile.get("compress", "deflate"),
        }
    )
    if "transform" not in out_profile:
        out_profile["transform"] = rasterio.transform.from_origin(0, 0, 1, 1)

    with rasterio.open(path, "w", **out_profile) as dataset:
        dataset.write(write_array_data)

