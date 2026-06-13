from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import requests
from rasterio.io import MemoryFile
from tqdm import tqdm

from geo_analiz.download_data import scale_sar
from geo_analiz.features.indices import classify_index_baseline


PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_DATA_BBOX_URL = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/{bbox}.tif"
S2_ASSETS = ["B02", "B03", "B04", "B08", "B11", "B12"]
SCL_ASSET = "SCL"
CLOUD_SCL_CLASSES = {0, 1, 3, 8, 9, 10}
SNOW_ICE_SCL_CLASS = 11

DEFAULT_AOIS = [
    # Northern Novaya Zemlya, Cape Zhelaniya / Zayachya Bay sector.
    ("north_cape_water_land_2023", [68.0, 76.55, 69.6, 77.15]),
    ("north_cape_land_ice_2023", [68.2, 76.80, 68.95, 77.05]),
    # East coast and glacier-adjacent sectors; broad boxes tolerate STAC tiling.
    ("east_coast_glacier_2023", [63.0, 75.0, 66.0, 75.8]),
    ("central_glacier_2023", [60.0, 74.0, 62.0, 74.8]),
    ("west_glacier_2023", [55.0, 74.5, 58.0, 75.2]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create balanced Sentinel-2 + Sentinel-1 + DEM patches via "
            "Planetary Computer bbox API."
        )
    )
    parser.add_argument("--output-root", default="data/pc_balanced")
    parser.add_argument("--datetime", default="2023-07-15T00:00:00Z/2023-09-30T23:59:59Z")
    parser.add_argument("--cloud-cover-lt", type=float, default=35.0)
    parser.add_argument("--items-per-aoi", type=int, default=2)
    parser.add_argument("--attempts-per-item", type=int, default=40)
    parser.add_argument("--target-patches", type=int, default=160)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--meters-per-pixel", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-ignore-fraction", type=float, default=0.45)
    parser.add_argument("--max-water-only", type=int, default=35)
    parser.add_argument("--min-ice-fraction", type=float, default=0.01)
    parser.add_argument("--min-land-fraction", type=float, default=0.01)
    parser.add_argument("--min-transition-fraction", type=float, default=0.002)
    parser.add_argument("--allow-missing-sar", action="store_true")
    parser.add_argument("--allow-missing-dem", action="store_true")
    parser.add_argument(
        "--aoi",
        action="append",
        choices=[name for name, _ in DEFAULT_AOIS],
        help="Limit download to one or more built-in AOIs. Repeat the option to use several AOIs.",
    )
    return parser.parse_args()


def stac_search(
    collection: str,
    bbox: list[float],
    datetime_interval: str,
    limit: int,
    **extra,
) -> list[dict]:
    payload: dict[str, Any] = {
        "collections": [collection],
        "bbox": bbox,
        "datetime": datetime_interval,
        "limit": limit,
    }
    payload.update(extra)
    response = requests.post(PC_STAC_URL, json=payload, timeout=120)
    response.raise_for_status()
    return response.json().get("features", [])


def parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def nearest_item(items: list[dict], target_datetime: datetime | None) -> dict | None:
    if not items:
        return None
    if target_datetime is None:
        return items[0]
    return min(
        items,
        key=lambda item: abs(
            (parse_datetime(item.get("properties", {}).get("datetime")) or target_datetime)
            - target_datetime
        ),
    )


def query_s2_items(
    bbox: list[float],
    datetime_interval: str,
    limit: int,
    cloud_cover_lt: float,
) -> list[dict]:
    return stac_search(
        "sentinel-2-l2a",
        bbox,
        datetime_interval,
        limit=limit,
        query={"eo:cloud_cover": {"lt": cloud_cover_lt}},
        sortby=[{"field": "properties.eo:cloud_cover", "direction": "asc"}],
    )


def query_s1_items(bbox: list[float], datetime_interval: str, limit: int = 80) -> list[dict]:
    return stac_search("sentinel-1-grd", bbox, datetime_interval, limit=limit)


def query_s1_item(
    bbox: list[float],
    datetime_interval: str,
    target_datetime: datetime | None,
) -> dict | None:
    items = query_s1_items(bbox, datetime_interval)
    return nearest_item(items, target_datetime)


def query_dem_item(bbox: list[float]) -> dict | None:
    payload = {"collections": ["cop-dem-glo-30"], "bbox": bbox, "limit": 1}
    response = requests.post(PC_STAC_URL, json=payload, timeout=120)
    response.raise_for_status()
    items = response.json().get("features", [])
    return items[0] if items else None


def bbox_to_text(bbox: list[float] | tuple[float, float, float, float]) -> str:
    return ",".join(f"{value:.8f}" for value in bbox)


def intersects_bbox(
    a: list[float] | tuple[float, float, float, float],
    b: list[float] | tuple[float, float, float, float],
) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def nearest_intersecting_item(
    items: list[dict],
    bbox: list[float] | tuple[float, float, float, float],
    target_datetime: datetime | None,
) -> dict | None:
    intersecting = [
        item for item in items if item.get("bbox") and intersects_bbox(item["bbox"], bbox)
    ]
    return nearest_item(intersecting, target_datetime)


def data_api_read(
    collection: str,
    item_id: str,
    bbox: list[float] | tuple[float, float, float, float],
    assets: list[str],
    width: int,
    height: int,
    resampling: str = "bilinear",
) -> np.ndarray:
    url = PC_DATA_BBOX_URL.format(bbox=bbox_to_text(bbox))
    params: list[tuple[str, str | int]] = [
        ("collection", collection),
        ("item", item_id),
        ("asset_as_band", "true"),
        ("width", width),
        ("height", height),
        ("resampling", resampling),
    ]
    params.extend(("assets", asset) for asset in assets)
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    with MemoryFile(response.content) as memory_file:
        with memory_file.open() as src:
            return src.read()


def random_patch_bbox(
    aoi_bbox: list[float],
    patch_size: int,
    meters_per_pixel: float,
    rng: random.Random,
) -> tuple[float, float, float, float]:
    min_lon, min_lat, max_lon, max_lat = aoi_bbox
    center_lat = rng.uniform(min_lat, max_lat)
    meters = patch_size * meters_per_pixel
    lat_span = meters / 111_320.0
    lon_span = meters / (111_320.0 * max(math.cos(math.radians(center_lat)), 0.05))
    lon_span = min(lon_span, max_lon - min_lon)
    lat_span = min(lat_span, max_lat - min_lat)
    center_lon = rng.uniform(min_lon + lon_span / 2, max_lon - lon_span / 2)
    center_lat = min(max(center_lat, min_lat + lat_span / 2), max_lat - lat_span / 2)
    return (
        center_lon - lon_span / 2,
        center_lat - lat_span / 2,
        center_lon + lon_span / 2,
        center_lat + lat_span / 2,
    )


def scale_reflectance(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    if float(np.nanmax(array)) > 2.0:
        array = array / 10000.0
    return np.clip(np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.5)


def scale_dem(array: np.ndarray) -> np.ndarray:
    return np.nan_to_num(array.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def has_sar_signal(stack: np.ndarray) -> bool:
    sar = stack[6:8]
    finite = sar[np.isfinite(sar)]
    return bool(finite.size and np.nanstd(finite) > 1e-3 and np.nanmax(np.abs(finite)) > 1e-3)


def has_dem_signal(stack: np.ndarray, mask: np.ndarray) -> bool:
    dem = stack[8]
    finite = dem[np.isfinite(dem)]
    if not finite.size:
        return False
    fractions = class_fractions(mask)
    if fractions.get(1, 0.0) > 0.95:
        return True
    return bool(np.nanmax(np.abs(finite)) > 1e-3)


def make_patch(
    s2_item: dict,
    s1_item: dict | None,
    dem_item: dict | None,
    bbox: tuple[float, float, float, float],
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    s2 = data_api_read(
        "sentinel-2-l2a",
        s2_item["id"],
        bbox,
        S2_ASSETS,
        patch_size,
        patch_size,
        resampling="bilinear",
    )
    optical = np.stack([scale_reflectance(s2[idx]) for idx in range(6)], axis=0)

    scl = data_api_read(
        "sentinel-2-l2a",
        s2_item["id"],
        bbox,
        [SCL_ASSET],
        patch_size,
        patch_size,
        resampling="nearest",
    )[0].astype(np.uint8)

    if s1_item is not None:
        asset_names = (
            ["vv", "vh"] if {"vv", "vh"}.issubset(s1_item.get("assets", {})) else ["hh", "hv"]
        )
        sar_raw = data_api_read(
            "sentinel-1-grd",
            s1_item["id"],
            bbox,
            asset_names,
            patch_size,
            patch_size,
            resampling="bilinear",
        )
        sar = np.stack([scale_sar(sar_raw[idx]) for idx in range(2)], axis=0)
    else:
        sar = np.zeros((2, patch_size, patch_size), dtype=np.float32)

    if dem_item is not None:
        dem_raw = data_api_read(
            "cop-dem-glo-30",
            dem_item["id"],
            bbox,
            ["data"],
            patch_size,
            patch_size,
            resampling="bilinear",
        )
        dem = scale_dem(dem_raw[0])
    else:
        dem = np.zeros((patch_size, patch_size), dtype=np.float32)

    stack = np.concatenate([optical, sar, dem[None]], axis=0).astype(np.float32)
    mask = classify_index_baseline(stack)
    mask[scl == SNOW_ICE_SCL_CLASS] = 0
    mask[np.isin(scl, list(CLOUD_SCL_CLASSES))] = 255
    return stack, mask


def class_fractions(mask: np.ndarray) -> dict[int, float]:
    valid = mask != 255
    valid_count = int(valid.sum())
    if valid_count == 0:
        return {}
    return {class_id: float(np.mean(mask[valid] == class_id)) for class_id in range(4)}


def should_keep(
    mask: np.ndarray,
    counts: Counter,
    water_only_count: int,
    args: argparse.Namespace,
) -> tuple[bool, str]:
    ignore_fraction = float(np.mean(mask == 255))
    if ignore_fraction > args.max_ignore_fraction:
        return False, "ignore"

    fractions = class_fractions(mask)
    if not fractions:
        return False, "empty"
    if fractions.get(0, 0.0) >= args.min_ice_fraction:
        return True, "ice"
    if fractions.get(2, 0.0) >= args.min_land_fraction:
        return True, "land"
    if fractions.get(3, 0.0) >= args.min_transition_fraction:
        return True, "transition"
    if fractions.get(1, 0.0) > 0.95 and water_only_count < args.max_water_only:
        return True, "water"
    return False, "low_signal"


def write_manifest(output_root: Path, records: list[dict[str, str]]) -> None:
    manifest_dir = output_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in {
        "all": records,
    }.items():
        with (manifest_dir / f"{split_name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["image", "mask"])
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    output_root = Path(args.output_root)
    patches_dir = output_root / "patches"
    masks_dir = output_root / "masks"
    patches_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, str]] = []
    metadata: list[dict[str, Any]] = []
    class_counts: Counter = Counter()
    reject_counts: Counter = Counter()
    water_only_count = 0

    aoi_items: list[tuple[str, list[float], dict, list[dict]]] = []
    selected_aois = [
        (aoi_name, aoi_bbox)
        for aoi_name, aoi_bbox in DEFAULT_AOIS
        if args.aoi is None or aoi_name in set(args.aoi)
    ]
    for aoi_name, aoi_bbox in selected_aois:
        s2_items = query_s2_items(aoi_bbox, args.datetime, args.items_per_aoi, args.cloud_cover_lt)
        s1_items = query_s1_items(aoi_bbox, args.datetime)
        for s2_item in s2_items:
            aoi_items.append((aoi_name, aoi_bbox, s2_item, s1_items))

    rng.shuffle(aoi_items)
    progress = tqdm(total=args.target_patches, desc="pc patches")
    try:
        for aoi_name, aoi_bbox, s2_item, s1_items in aoi_items:
            for _ in range(args.attempts_per_item):
                if len(records) >= args.target_patches:
                    break
                patch_bbox = random_patch_bbox(
                    aoi_bbox,
                    args.patch_size,
                    args.meters_per_pixel,
                    rng,
                )
                target_datetime = parse_datetime(s2_item["properties"]["datetime"])
                s1_item = nearest_intersecting_item(s1_items, patch_bbox, target_datetime)
                if s1_item is None:
                    s1_item = query_s1_item(list(patch_bbox), args.datetime, target_datetime)
                if s1_item is None and not args.allow_missing_sar:
                    reject_counts["no_s1"] += 1
                    continue

                dem_item = query_dem_item(list(patch_bbox))
                if dem_item is None and not args.allow_missing_dem:
                    reject_counts["no_dem"] += 1
                    continue

                try:
                    stack, mask = make_patch(
                        s2_item,
                        s1_item,
                        dem_item,
                        patch_bbox,
                        args.patch_size,
                    )
                except requests.RequestException as exc:
                    reject_counts["request"] += 1
                    metadata.append({"aoi": aoi_name, "bbox": patch_bbox, "error": str(exc)})
                    continue

                if not args.allow_missing_sar and not has_sar_signal(stack):
                    reject_counts["empty_sar"] += 1
                    continue
                if not args.allow_missing_dem and not has_dem_signal(stack, mask):
                    reject_counts["empty_dem"] += 1
                    continue

                keep, reason = should_keep(mask, class_counts, water_only_count, args)
                if not keep:
                    reject_counts[reason] += 1
                    continue

                if reason == "water":
                    water_only_count += 1
                patch_id = f"{len(records):05d}_{aoi_name}_{s2_item['id']}"
                patch_name = f"{patch_id}.npy"
                mask_name = f"mask_{patch_id}.npy"
                np.save(patches_dir / patch_name, stack)
                np.save(masks_dir / mask_name, mask)
                values, counts = np.unique(mask, return_counts=True)
                class_counts.update(
                    {int(value): int(count) for value, count in zip(values, counts)}
                )
                records.append(
                    {
                        "image": f"pc_balanced/patches/{patch_name}",
                        "mask": f"pc_balanced/masks/{mask_name}",
                    }
                )
                metadata.append(
                    {
                        "image": records[-1]["image"],
                        "mask": records[-1]["mask"],
                        "aoi": aoi_name,
                        "bbox": patch_bbox,
                        "s2_item": s2_item["id"],
                        "s2_datetime": s2_item["properties"].get("datetime"),
                        "s2_cloud_cover": s2_item["properties"].get("eo:cloud_cover"),
                        "s1_item": s1_item["id"] if s1_item else None,
                        "dem_item": dem_item["id"] if dem_item else None,
                        "class_counts": {
                            str(int(value)): int(count) for value, count in zip(values, counts)
                        },
                    }
                )
                progress.update(1)
            if len(records) >= args.target_patches:
                break
    finally:
        progress.close()

    write_manifest(output_root, records)
    with (output_root / "metadata.jsonl").open("w", encoding="utf-8") as file:
        for row in metadata:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"saved={len(records)} class_counts={dict(class_counts)} rejects={dict(reject_counts)}")


if __name__ == "__main__":
    main()
