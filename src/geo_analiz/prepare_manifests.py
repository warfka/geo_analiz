from __future__ import annotations

import argparse
import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path


SUPPORTED_SUFFIXES = {".tif", ".tiff", ".npy", ".npz"}


@dataclass(frozen=True)
class Pair:
    image: Path
    mask: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build train/val/test CSV manifests from image patches and class masks."
    )
    parser.add_argument("--root", default="data", help="Data root used for relative CSV paths.")
    parser.add_argument("--images-dir", default="data/patches", help="Directory with CHW patches.")
    parser.add_argument("--masks-dir", default="data/masks", help="Directory with class masks.")
    parser.add_argument("--output-dir", default="data/manifests", help="Output manifest directory.")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pairing",
        choices=["auto", "exact", "numeric"],
        default="auto",
        help="How to match image patches to masks.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Read all pairs and verify that image/mask spatial shapes match.",
    )
    return parser.parse_args()


def iter_arrays(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*") if path.suffix.lower() in SUPPORTED_SUFFIXES)


def normalize_stem(path: Path) -> str:
    stem = path.stem.lower()
    stem = re.sub(r"^(image|img|patch|mask|label|labels|class|classes)[_-]+", "", stem)
    stem = re.sub(r"[_-]+(image|img|patch|mask|label|labels|class|classes)$", "", stem)
    return stem


def numeric_key(path: Path) -> str | None:
    matches = re.findall(r"\d+", path.stem)
    if not matches:
        return None
    return matches[-1].lstrip("0") or "0"


def unique_lookup(paths: list[Path], mode: str) -> dict[str, Path]:
    lookup: dict[str, Path] = {}
    duplicates: set[str] = set()
    for path in paths:
        key = normalize_stem(path) if mode == "exact" else numeric_key(path)
        if key is None:
            continue
        if key in lookup:
            duplicates.add(key)
        lookup[key] = path
    for key in duplicates:
        lookup.pop(key, None)
    return lookup


def pair_files(images: list[Path], masks: list[Path], pairing: str) -> list[Pair]:
    modes = ["exact", "numeric"] if pairing == "auto" else [pairing]
    pairs: dict[Path, Pair] = {}
    for mode in modes:
        mask_lookup = unique_lookup(masks, mode)
        for image in images:
            if image in pairs:
                continue
            key = normalize_stem(image) if mode == "exact" else numeric_key(image)
            if key is None:
                continue
            mask = mask_lookup.get(key)
            if mask is not None:
                pairs[image] = Pair(image=image, mask=mask)
    return [pairs[image] for image in sorted(pairs)]


def relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def split_pairs(
    pairs: list[Pair],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[Pair]]:
    total = train_ratio + val_ratio + test_ratio
    if total <= 0:
        raise ValueError("Split ratios must sum to a positive value.")
    train_ratio /= total
    val_ratio /= total

    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    train_end = int(round(len(shuffled) * train_ratio))
    val_end = train_end + int(round(len(shuffled) * val_ratio))
    if len(shuffled) >= 3:
        train_end = min(max(train_end, 1), len(shuffled) - 2)
        val_end = min(max(val_end, train_end + 1), len(shuffled) - 1)
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def validate_pairs(pairs: list[Pair]) -> None:
    from geo_analiz.io import read_array

    for pair in pairs:
        image = read_array(pair.image)
        mask = read_array(pair.mask)
        if image.shape[-2:] != mask.shape[-2:]:
            raise ValueError(
                f"Shape mismatch: {pair.image} has {image.shape[-2:]}, "
                f"{pair.mask} has {mask.shape[-2:]}."
            )


def write_manifest(path: Path, pairs: list[Pair], root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "mask"])
        writer.writeheader()
        for pair in pairs:
            writer.writerow(
                {
                    "image": relative_or_absolute(pair.image, root),
                    "mask": relative_or_absolute(pair.mask, root),
                }
            )


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    images_dir = Path(args.images_dir)
    masks_dir = Path(args.masks_dir)
    output_dir = Path(args.output_dir)

    images = iter_arrays(images_dir)
    masks = iter_arrays(masks_dir)
    pairs = pair_files(images, masks, args.pairing)
    if not pairs:
        raise SystemExit(
            f"No image/mask pairs found. Images: {len(images)} in {images_dir}; "
            f"masks: {len(masks)} in {masks_dir}."
        )
    if args.validate:
        validate_pairs(pairs)

    splits = split_pairs(pairs, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)
    for name, split_pairs_ in splits.items():
        write_manifest(output_dir / f"{name}.csv", split_pairs_, root)
        print(f"{name}: {len(split_pairs_)} pairs -> {output_dir / f'{name}.csv'}")
    print(f"total: {len(pairs)} matched pairs")


if __name__ == "__main__":
    main()

