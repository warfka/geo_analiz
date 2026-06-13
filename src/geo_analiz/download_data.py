from __future__ import annotations

import argparse
import json
import math
import random
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.warp import transform_bounds
from rasterio.windows import Window, bounds as window_bounds, from_bounds
from tqdm import tqdm

from geo_analiz.features.indices import classify_index_baseline


STAC_URL = "https://earth-search.aws.element84.com/v1/search"
PLANETARY_COMPUTER_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PLANETARY_COMPUTER_SIGN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
S2_COLLECTION = "sentinel-2-l2a"
S1_COLLECTION = "sentinel-1-grd"
DEM_COLLECTION = "cop-dem-glo-30"

S2_ASSETS = ["blue", "green", "red", "nir", "swir16", "swir22"]
CLOUD_SCL_CLASSES = {0, 1, 3, 8, 9, 10}
SNOW_ICE_SCL_CLASS = 11


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a bounded public Sentinel-2/Sentinel-1/DEM dataset and cut training patches."
    )
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        default=[68.0, 76.55, 69.6, 77.15],
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help="AOI bbox in EPSG:4326. Default is a small northern Novaya Zemlya AOI.",
    )
    parser.add_argument(
        "--datetime",
        default="2023-07-15T00:00:00Z/2023-09-30T23:59:59Z",
        help="STAC datetime interval in RFC3339 interval format.",
    )
    parser.add_argument("--cloud-cover-lt", type=float, default=20.0)
    parser.add_argument("--max-items", type=int, default=1)
    parser.add_argument("--patches-per-item", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--patches-dir", default="data/downloaded/patches")
    parser.add_argument("--masks-dir", default="data/downloaded/masks")
    parser.add_argument("--with-sentinel1", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--with-dem", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--sentinel1-source",
        choices=["planetary-computer", "earth-search"],
        default="planetary-computer",
        help="Use Planetary Computer signed terrain-corrected COGs for Sentinel-1 by default.",
    )
    parser.add_argument(
        "--max-ignore-fraction",
        type=float,
        default=0.70,
        help="Skip patches where pseudo-mask ignore/no-data fraction exceeds this value.",
    )
    return parser.parse_args()


def stac_search(collection: str, bbox: list[float], datetime_interval: str, limit: int, **extra) -> list[dict]:
    payload: dict[str, Any] = {
        "collections": [collection],
        "bbox": bbox,
        "datetime": datetime_interval,
        "limit": limit,
    }
    payload.update(extra)
    response = requests.post(STAC_URL, json=payload, timeout=120)
    response.raise_for_status()
    return response.json().get("features", [])


def stac_search_url(
    stac_url: str,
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
    response = requests.post(stac_url, json=payload, timeout=120)
    response.raise_for_status()
    return response.json().get("features", [])


def query_sentinel2(args: argparse.Namespace) -> list[dict]:
    return stac_search(
        S2_COLLECTION,
        args.bbox,
        args.datetime,
        limit=max(args.max_items, 1),
        query={"eo:cloud_cover": {"lt": args.cloud_cover_lt}},
        sortby=[{"field": "properties.eo:cloud_cover", "direction": "asc"}],
    )


def parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def choose_nearest_item(items: list[dict], target: datetime | None) -> dict | None:
    if not items:
        return None
    if target is None:
        return items[0]
    return min(
        items,
        key=lambda item: abs(
            (parse_datetime(item.get("properties", {}).get("datetime")) or target) - target
        ),
    )


def query_sentinel1(args: argparse.Namespace, target_datetime: datetime | None) -> dict | None:
    stac_url = PLANETARY_COMPUTER_STAC_URL if args.sentinel1_source == "planetary-computer" else STAC_URL
    items = stac_search_url(stac_url, S1_COLLECTION, args.bbox, args.datetime, limit=50)
    item = choose_nearest_item(items, target_datetime)
    if item is not None and args.sentinel1_source == "planetary-computer":
        item = dict(item)
        item["collection"] = "sentinel-1-grd-pc"
    return item


def query_dem(args: argparse.Namespace) -> list[dict]:
    payload = {
        "collections": [DEM_COLLECTION],
        "bbox": args.bbox,
        "limit": 10,
    }
    response = requests.post(STAC_URL, json=payload, timeout=120)
    response.raise_for_status()
    return response.json().get("features", [])


def s3_to_https(href: str) -> str:
    if not href.startswith("s3://"):
        return href
    without_scheme = href.removeprefix("s3://")
    bucket, key = without_scheme.split("/", 1)
    return f"https://{bucket}.s3.amazonaws.com/{key}"


def sign_planetary_computer_href(href: str) -> str:
    if "blob.core.windows.net" not in href:
        return href
    response = requests.get(
        PLANETARY_COMPUTER_SIGN_URL,
        params={"href": href},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["href"]


def url_suffix(href: str) -> str:
    parsed = urllib.parse.urlparse(s3_to_https(href))
    return Path(parsed.path).suffix or ".tif"


def download_file(url: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    url = sign_planetary_computer_href(s3_to_https(url))
    if path.exists() and path.stat().st_size > 0:
        return path

    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        temp_path = path.with_suffix(path.suffix + ".part")
        with temp_path.open("wb") as file, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=path.name,
            leave=False,
        ) as progress:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                file.write(chunk)
                progress.update(len(chunk))
        temp_path.replace(path)
    return path


def asset_path(raw_dir: Path, item: dict, asset_name: str, suffix: str = ".tif") -> Path:
    safe_id = item["id"].replace("/", "_")
    return raw_dir / item["collection"] / safe_id / f"{asset_name}{suffix}"


def download_item_assets(raw_dir: Path, item: dict, asset_names: list[str]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for asset_name in asset_names:
        asset = item.get("assets", {}).get(asset_name)
        if not asset:
            raise ValueError(f"Item {item['id']} has no asset {asset_name!r}.")
        href = asset["href"]
        suffix = url_suffix(href)
        path = asset_path(raw_dir, item, asset_name, suffix=suffix)
        print(f"Downloading {item['id']}:{asset_name}")
        paths[asset_name] = download_file(href, path)
    return paths


def available_sar_assets(item: dict | None) -> list[str]:
    if item is None:
        return []
    assets = item.get("assets", {})
    if "vv" in assets and "vh" in assets:
        return ["vv", "vh"]
    if "hh" in assets and "hv" in assets:
        return ["hh", "hv"]
    return []


def filter_georeferenced(paths: dict[str, Path]) -> dict[str, Path]:
    georeferenced: dict[str, Path] = {}
    for name, path in paths.items():
        with rasterio.open(path) as src:
            if src.crs is None:
                print(f"Skipping {path}: raster has no CRS; terrain correction is required first.")
                continue
        georeferenced[name] = path
    return georeferenced


def read_planetary_computer_sar_patch(
    item: dict,
    asset_names: list[str],
    ref_bounds: tuple[float, float, float, float],
    ref_crs: Any,
    out_size: int,
) -> list[np.ndarray]:
    lonlat_bounds = transform_bounds(ref_crs, "EPSG:4326", *ref_bounds, densify_pts=21)
    bbox_text = ",".join(f"{value:.8f}" for value in lonlat_bounds)
    url = f"https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/{bbox_text}.tif"
    params: list[tuple[str, str | int]] = [
        ("collection", S1_COLLECTION),
        ("item", item["id"]),
        ("asset_as_band", "true"),
        ("width", out_size),
        ("height", out_size),
        ("resampling", "bilinear"),
    ]
    params.extend(("assets", asset_name) for asset_name in asset_names)
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    with MemoryFile(response.content) as memory_file:
        with memory_file.open() as src:
            data = src.read()
    return [scale_sar(data[idx]) for idx in range(min(data.shape[0], 2))]


def read_window_resampled(
    path: Path,
    ref_bounds: tuple[float, float, float, float],
    ref_crs: Any,
    out_size: int,
    resampling: Resampling,
    fill_value: float = 0.0,
) -> np.ndarray:
    with rasterio.open(path) as src:
        dst_bounds = transform_bounds(ref_crs, src.crs, *ref_bounds, densify_pts=21)
        window = from_bounds(*dst_bounds, transform=src.transform)
        data = src.read(
            1,
            window=window,
            out_shape=(out_size, out_size),
            boundless=True,
            fill_value=fill_value,
            resampling=resampling,
        )
    return data


def scale_reflectance(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    valid = array[np.isfinite(array)]
    if valid.size and float(np.nanmax(valid)) > 2.0:
        array = array / 10000.0
    return np.clip(np.nan_to_num(array, nan=0.0), 0.0, 1.5)


def scale_sar(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    max_value = float(np.nanmax(array)) if array.size else 0.0
    min_value = float(np.nanmin(array)) if array.size else 0.0
    if max_value > 100.0:
        array = 10.0 * np.log10(np.maximum(array, 1.0)) - 30.0
    elif max_value > 0.0 and min_value >= 0.0:
        array = 10.0 * np.log10(np.maximum(array, 1e-6))
    return np.clip(array, -40.0, 10.0)


def scale_dem(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


def clip_window_to_dataset(window: Window, width: int, height: int) -> Window:
    col_off = max(0, int(math.floor(window.col_off)))
    row_off = max(0, int(math.floor(window.row_off)))
    col_max = min(width, int(math.ceil(window.col_off + window.width)))
    row_max = min(height, int(math.ceil(window.row_off + window.height)))
    return Window(col_off, row_off, max(0, col_max - col_off), max(0, row_max - row_off))


def sample_windows(
    reference_path: Path,
    bbox: list[float],
    patch_size: int,
    count: int,
    seed: int,
) -> list[tuple[Window, tuple[float, float, float, float], Any]]:
    rng = random.Random(seed)
    with rasterio.open(reference_path) as ref:
        aoi_bounds = transform_bounds("EPSG:4326", ref.crs, *bbox, densify_pts=21)
        aoi_window = clip_window_to_dataset(from_bounds(*aoi_bounds, transform=ref.transform), ref.width, ref.height)
        if aoi_window.width <= 0 or aoi_window.height <= 0:
            raise ValueError("AOI does not overlap the selected Sentinel-2 item.")

        windows = []
        max_col = max(0, int(aoi_window.col_off + aoi_window.width - patch_size))
        max_row = max(0, int(aoi_window.row_off + aoi_window.height - patch_size))
        min_col = int(aoi_window.col_off)
        min_row = int(aoi_window.row_off)
        for _ in range(count):
            if aoi_window.width >= patch_size and aoi_window.height >= patch_size:
                col = rng.randint(min_col, max_col)
                row = rng.randint(min_row, max_row)
                window = Window(col, row, patch_size, patch_size)
            else:
                window = aoi_window
            ref_bounds = window_bounds(window, ref.transform)
            windows.append((window, ref_bounds, ref.crs))
    return windows


def create_patch(
    s2_paths: dict[str, Path],
    sar_paths: dict[str, Path],
    sar_item: dict | None,
    sar_asset_names: list[str],
    sar_source: str,
    dem_paths: list[Path],
    ref_window: Window,
    ref_bounds: tuple[float, float, float, float],
    ref_crs: Any,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    optical = []
    for asset_name in S2_ASSETS:
        data = read_window_resampled(
            s2_paths[asset_name],
            ref_bounds,
            ref_crs,
            patch_size,
            Resampling.bilinear,
        )
        optical.append(scale_reflectance(data))

    if sar_source == "planetary-computer" and sar_item is not None and sar_asset_names:
        try:
            sar = read_planetary_computer_sar_patch(
                sar_item,
                sar_asset_names,
                ref_bounds,
                ref_crs,
                patch_size,
            )
        except requests.RequestException as exc:
            print(f"Sentinel-1 Data API request failed for {sar_item['id']}: {exc}")
            sar = []
    elif sar_paths:
        sar = [
            scale_sar(
                read_window_resampled(path, ref_bounds, ref_crs, patch_size, Resampling.bilinear)
            )
            for path in sar_paths.values()
        ]
    else:
        sar = [np.zeros((patch_size, patch_size), dtype=np.float32) for _ in range(2)]

    if len(sar) == 1:
        sar.append(np.zeros((patch_size, patch_size), dtype=np.float32))
    if len(sar) > 2:
        sar = sar[:2]

    dem_candidates = []
    for dem_path in dem_paths:
        dem = scale_dem(
            read_window_resampled(dem_path, ref_bounds, ref_crs, patch_size, Resampling.bilinear)
        )
        if np.any(dem != 0):
            dem_candidates.append(dem)
    dem = dem_candidates[0] if dem_candidates else np.zeros((patch_size, patch_size), dtype=np.float32)

    stack = np.stack([*optical, *sar, dem], axis=0).astype(np.float32)

    scl = read_window_resampled(
        s2_paths["scl"],
        ref_bounds,
        ref_crs,
        patch_size,
        Resampling.nearest,
    ).astype(np.uint8)
    mask = classify_index_baseline(stack)
    mask[scl == SNOW_ICE_SCL_CLASS] = 0
    mask[np.isin(scl, list(CLOUD_SCL_CLASSES))] = 255
    return stack, mask


def write_metadata(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    patches_dir = Path(args.patches_dir)
    masks_dir = Path(args.masks_dir)
    patches_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    s2_items = query_sentinel2(args)
    if not s2_items:
        raise SystemExit("No Sentinel-2 items found for the requested AOI/date/cloud filters.")

    dem_items = query_dem(args) if args.with_dem else []
    dem_paths: list[Path] = []
    if dem_items:
        for dem_item in dem_items:
            dem_paths.extend(download_item_assets(raw_dir, dem_item, ["data"]).values())

    metadata_rows: list[dict[str, Any]] = []
    saved = 0
    for item_index, s2_item in enumerate(s2_items[: args.max_items]):
        s2_datetime = parse_datetime(s2_item.get("properties", {}).get("datetime"))
        s2_paths = download_item_assets(raw_dir, s2_item, [*S2_ASSETS, "scl"])

        sar_paths: dict[str, Path] = {}
        sar_item = None
        sar_asset_names: list[str] = []
        if args.with_sentinel1:
            sar_item = query_sentinel1(args, s2_datetime)
            sar_asset_names = available_sar_assets(sar_item)
            if sar_item and sar_asset_names:
                if args.sentinel1_source == "planetary-computer":
                    print(
                        f"Using Sentinel-1 {sar_item['id']} via Planetary Computer Data API "
                        f"assets={sar_asset_names}"
                    )
                else:
                    sar_paths = download_item_assets(raw_dir, sar_item, sar_asset_names)
                    sar_paths = filter_georeferenced(sar_paths)

        windows = sample_windows(
            s2_paths["red"],
            args.bbox,
            args.patch_size,
            args.patches_per_item,
            seed=args.seed + item_index,
        )
        for patch_index, (ref_window, ref_bounds, ref_crs) in enumerate(windows):
            stack, mask = create_patch(
                s2_paths,
                sar_paths,
                sar_item,
                sar_asset_names,
                args.sentinel1_source,
                dem_paths,
                ref_window,
                ref_bounds,
                ref_crs,
                args.patch_size,
            )
            ignore_fraction = float(np.mean(mask == 255))
            if ignore_fraction > args.max_ignore_fraction:
                continue

            patch_name = f"{s2_item['id']}_{patch_index:03d}.npy"
            mask_name = f"mask_{s2_item['id']}_{patch_index:03d}.npy"
            np.save(patches_dir / patch_name, stack)
            np.save(masks_dir / mask_name, mask)
            saved += 1
            metadata_rows.append(
                {
                    "patch": str(patches_dir / patch_name),
                    "mask": str(masks_dir / mask_name),
                    "sentinel2_item": s2_item["id"],
                    "sentinel2_datetime": s2_item.get("properties", {}).get("datetime"),
                    "sentinel2_cloud_cover": s2_item.get("properties", {}).get("eo:cloud_cover"),
                    "sentinel1_item": sar_item["id"] if sar_item else None,
                    "sentinel1_assets": sar_asset_names,
                    "bbox": args.bbox,
                    "ref_bounds": ref_bounds,
                    "ignore_fraction": ignore_fraction,
                }
            )

    write_metadata(Path(args.patches_dir).parent / "metadata.jsonl", metadata_rows)
    print(f"Saved {saved} real-data patches to {patches_dir} and masks to {masks_dir}.")


if __name__ == "__main__":
    main()
