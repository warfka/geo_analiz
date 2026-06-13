from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class IslandCandidate:
    component_id: int
    pixel_count: int
    bbox_row_min: int
    bbox_col_min: int
    bbox_row_max: int
    bbox_col_max: int
    water_ring_fraction: float
    early_land_fraction: float
    mean_land_confidence: float | None = None


def binary_dilation(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for row_offset in range(2 * radius + 1):
        for col_offset in range(2 * radius + 1):
            out |= padded[
                row_offset : row_offset + mask.shape[0],
                col_offset : col_offset + mask.shape[1],
            ]
    return out


def connected_components(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, int]:
    mask = np.asarray(mask, dtype=bool)
    labels = np.zeros(mask.shape, dtype=np.int32)
    component_id = 0
    if connectivity == 4:
        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:
        neighbors = [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ]

    height, width = mask.shape
    for row in range(height):
        for col in range(width):
            if not mask[row, col] or labels[row, col] != 0:
                continue
            component_id += 1
            labels[row, col] = component_id
            queue: deque[tuple[int, int]] = deque([(row, col)])
            while queue:
                current_row, current_col = queue.popleft()
                for row_delta, col_delta in neighbors:
                    next_row = current_row + row_delta
                    next_col = current_col + col_delta
                    if not (0 <= next_row < height and 0 <= next_col < width):
                        continue
                    if mask[next_row, next_col] and labels[next_row, next_col] == 0:
                        labels[next_row, next_col] = component_id
                        queue.append((next_row, next_col))
    return labels, component_id


def _land_probability(probabilities: np.ndarray | None, land_class: int) -> np.ndarray | None:
    if probabilities is None:
        return None
    probabilities = np.asarray(probabilities)
    if probabilities.ndim == 3:
        return probabilities[land_class]
    return probabilities


def detect_new_islands(
    early_map: np.ndarray,
    late_map: np.ndarray,
    land_class: int = 2,
    water_class: int = 1,
    ignore_index: int = 255,
    min_pixels: int = 12,
    ring_radius: int = 2,
    min_water_ring_fraction: float = 0.55,
    max_early_land_fraction: float = 0.05,
    land_probabilities: np.ndarray | None = None,
) -> list[IslandCandidate]:
    """Detect event-level island candidates from early/late class maps."""
    early_map = np.asarray(early_map)
    late_map = np.asarray(late_map)
    if early_map.shape != late_map.shape:
        raise ValueError("early_map and late_map must have the same shape.")

    late_land = late_map == land_class
    valid = (early_map != ignore_index) & (late_map != ignore_index)
    labels, count = connected_components(late_land & valid, connectivity=8)
    land_probability = _land_probability(land_probabilities, land_class)
    candidates: list[IslandCandidate] = []

    for component_id in range(1, count + 1):
        component = labels == component_id
        pixel_count = int(component.sum())
        if pixel_count < min_pixels:
            continue

        rows, cols = np.where(component)
        early_land_fraction = float(np.mean(early_map[component] == land_class))
        if early_land_fraction > max_early_land_fraction:
            continue

        ring = binary_dilation(component, radius=ring_radius) & ~component & valid
        ring_pixels = int(ring.sum())
        if ring_pixels == 0:
            continue
        water_ring_fraction = float(np.mean(late_map[ring] == water_class))
        if water_ring_fraction < min_water_ring_fraction:
            continue

        mean_confidence = None
        if land_probability is not None:
            mean_confidence = float(np.mean(land_probability[component]))

        candidates.append(
            IslandCandidate(
                component_id=component_id,
                pixel_count=pixel_count,
                bbox_row_min=int(rows.min()),
                bbox_col_min=int(cols.min()),
                bbox_row_max=int(rows.max()),
                bbox_col_max=int(cols.max()),
                water_ring_fraction=water_ring_fraction,
                early_land_fraction=early_land_fraction,
                mean_land_confidence=mean_confidence,
            )
        )
    return candidates


def _bbox_polygon(candidate: IslandCandidate, transform: Any | None = None) -> list[list[float]]:
    row_min = candidate.bbox_row_min
    row_max = candidate.bbox_row_max + 1
    col_min = candidate.bbox_col_min
    col_max = candidate.bbox_col_max + 1
    corners = [(col_min, row_min), (col_max, row_min), (col_max, row_max), (col_min, row_max)]
    if transform is not None:
        corners = [tuple(transform * corner) for corner in corners]
    polygon = [[float(x), float(y)] for x, y in corners]
    polygon.append(polygon[0])
    return polygon


def write_candidates_geojson(
    candidates: list[IslandCandidate],
    path: str | Path,
    transform: Any | None = None,
    crs: Any | None = None,
) -> None:
    features = []
    for candidate in candidates:
        properties = asdict(candidate)
        features.append(
            {
                "type": "Feature",
                "properties": properties,
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [_bbox_polygon(candidate, transform=transform)],
                },
            }
        )
    collection: dict[str, Any] = {"type": "FeatureCollection", "features": features}
    if crs is not None:
        collection["crs"] = {"type": "name", "properties": {"name": str(crs)}}

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(collection, file, indent=2)

