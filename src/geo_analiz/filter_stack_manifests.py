from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build filtered segmentation manifests from one or more patch datasets."
    )
    parser.add_argument("--root", default="data")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="Dataset directory under root, for example pc_balanced. Repeat to combine datasets.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--min-sar-std", type=float, default=1e-3)
    parser.add_argument("--min-dem-abs", type=float, default=1e-3)
    parser.add_argument(
        "--allow-water-dem-zero",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--allow-missing-sar", action="store_true")
    parser.add_argument("--allow-missing-dem", action="store_true")
    return parser.parse_args()


def read_mask(mask_path: Path) -> np.ndarray:
    mask = np.load(mask_path)
    if mask.ndim == 3:
        return mask[0]
    return mask


def sar_ok(array: np.ndarray, min_std: float) -> bool:
    if array.shape[0] < 8:
        return False
    sar = array[6:8]
    finite = sar[np.isfinite(sar)]
    return bool(finite.size and np.nanstd(finite) > min_std and np.nanmax(np.abs(finite)) > 1e-3)


def dem_ok(array: np.ndarray, mask: np.ndarray, args: argparse.Namespace) -> bool:
    if array.shape[0] < 9:
        return False
    dem = array[8]
    finite = dem[np.isfinite(dem)]
    if not finite.size:
        return False
    valid = mask != args.ignore_index
    water_fraction = float(np.mean(mask[valid] == 1)) if int(valid.sum()) else 0.0
    has_relief = bool(np.nanmax(np.abs(finite)) > args.min_dem_abs)
    return has_relief or (args.allow_water_dem_zero and water_fraction > 0.95)


def mask_path_for(patches_dir: Path, masks_dir: Path, patch_path: Path) -> Path | None:
    relative = patch_path.relative_to(patches_dir)
    candidates = [masks_dir / f"mask_{relative.name}", masks_dir / relative]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def class_counts(mask: np.ndarray, ignore_index: int) -> Counter:
    valid = mask != ignore_index
    return Counter(mask[valid].astype(int).tolist())


def collect_records(args: argparse.Namespace) -> list[dict[str, str | int]]:
    root = Path(args.root)
    records: list[dict[str, str | int]] = []
    for dataset in args.dataset:
        dataset_root = root / dataset
        patches_dir = dataset_root / "patches"
        masks_dir = dataset_root / "masks"
        if not patches_dir.exists() or not masks_dir.exists():
            raise FileNotFoundError(f"Expected patches/ and masks/ under {dataset_root}")

        for patch_path in sorted(patches_dir.glob("*.npy")):
            mask_path = mask_path_for(patches_dir, masks_dir, patch_path)
            if mask_path is None:
                continue
            image = np.load(patch_path)
            mask = read_mask(mask_path)
            has_sar = sar_ok(image, float(args.min_sar_std))
            has_dem = dem_ok(image, mask, args)
            missing_sar = not has_sar and not args.allow_missing_sar
            missing_dem = not has_dem and not args.allow_missing_dem
            if missing_sar or missing_dem:
                continue

            counts = class_counts(mask, int(args.ignore_index))
            dominant = max(range(4), key=lambda class_id: counts.get(class_id, 0))
            records.append(
                {
                    "image": str(patch_path.relative_to(root)).replace("\\", "/"),
                    "mask": str(mask_path.relative_to(root)).replace("\\", "/"),
                    "dominant": dominant,
                }
            )
    return records


def split_records(
    records: list[dict[str, str | int]],
    args: argparse.Namespace,
) -> dict[str, list[dict[str, str | int]]]:
    rng = random.Random(int(args.seed))
    by_dominant: dict[int, list[dict[str, str | int]]] = {}
    for record in records:
        by_dominant.setdefault(int(record["dominant"]), []).append(record)
    for rows in by_dominant.values():
        rng.shuffle(rows)

    splits: dict[str, list[dict[str, str | int]]] = {"train": [], "val": [], "test": []}
    for rows in by_dominant.values():
        count = len(rows)
        val_count = max(1, round(count * float(args.val_fraction))) if count >= 3 else 0
        test_count = max(1, round(count * float(args.test_fraction))) if count >= 3 else 0
        if val_count + test_count >= count:
            val_count = 1 if count >= 2 else 0
            test_count = 1 if count >= 3 else 0
        splits["val"].extend(rows[:val_count])
        splits["test"].extend(rows[val_count : val_count + test_count])
        splits["train"].extend(rows[val_count + test_count :])

    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def write_manifest(path: Path, records: list[dict[str, str | int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "mask"])
        writer.writeheader()
        for record in records:
            writer.writerow({"image": record["image"], "mask": record["mask"]})


def summarize_split(
    name: str,
    records: list[dict[str, str | int]],
    root: Path,
    ignore_index: int,
) -> None:
    counts: Counter = Counter()
    for record in records:
        mask = read_mask(root / str(record["mask"]))
        values, value_counts = np.unique(mask, return_counts=True)
        counts.update({int(value): int(count) for value, count in zip(values, value_counts)})
    valid_counts = {key: value for key, value in counts.items() if key != ignore_index}
    ignore_count = counts.get(ignore_index, 0)
    print(f"{name}: {len(records)} patches class_counts={valid_counts} ignore={ignore_count}")


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = collect_records(args)
    splits = split_records(records, args)
    write_manifest(output_dir / "all.csv", records)
    for split_name, split_records_ in splits.items():
        write_manifest(output_dir / f"{split_name}.csv", split_records_)

    summarize_split("all", records, root, int(args.ignore_index))
    for split_name, split_records_ in splits.items():
        summarize_split(split_name, split_records_, root, int(args.ignore_index))


if __name__ == "__main__":
    main()
