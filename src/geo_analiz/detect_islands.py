from __future__ import annotations

import argparse

from geo_analiz.io import read_array
from geo_analiz.postprocessing import detect_new_islands, write_candidates_geojson


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect new-island candidates from class maps.")
    parser.add_argument("--early-map", required=True, help="Early-date class map.")
    parser.add_argument("--late-map", required=True, help="Late-date class map.")
    parser.add_argument("--output", required=True, help="Output GeoJSON path.")
    parser.add_argument("--land-prob", default=None, help="Optional late-date probability raster.")
    parser.add_argument("--land-class", type=int, default=2)
    parser.add_argument("--water-class", type=int, default=1)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--min-pixels", type=int, default=12)
    parser.add_argument("--ring-radius", type=int, default=2)
    parser.add_argument("--min-water-ring-fraction", type=float, default=0.55)
    parser.add_argument("--max-early-land-fraction", type=float, default=0.05)
    return parser.parse_args()


def _first_band(array):
    return array[0] if array.ndim == 3 else array


def main() -> None:
    args = parse_args()
    early_map = _first_band(read_array(args.early_map))
    late_map, profile = read_array(args.late_map, return_profile=True)
    late_map = _first_band(late_map)
    land_prob = read_array(args.land_prob) if args.land_prob else None

    candidates = detect_new_islands(
        early_map=early_map,
        late_map=late_map,
        land_class=args.land_class,
        water_class=args.water_class,
        ignore_index=args.ignore_index,
        min_pixels=args.min_pixels,
        ring_radius=args.ring_radius,
        min_water_ring_fraction=args.min_water_ring_fraction,
        max_early_land_fraction=args.max_early_land_fraction,
        land_probabilities=land_prob,
    )
    write_candidates_geojson(
        candidates,
        args.output,
        transform=profile.get("transform"),
        crs=profile.get("crs"),
    )
    print(f"Wrote {len(candidates)} island candidates to {args.output}.")


if __name__ == "__main__":
    main()

