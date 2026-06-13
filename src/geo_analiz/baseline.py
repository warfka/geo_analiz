from __future__ import annotations

import argparse

from geo_analiz.features import DEFAULT_CHANNEL_NAMES, classify_index_baseline
from geo_analiz.io import read_array, write_array


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an index-threshold segmentation baseline.")
    parser.add_argument("--image", required=True, help="Input feature stack path.")
    parser.add_argument("--output", required=True, help="Output class-map path.")
    parser.add_argument(
        "--channel-names",
        default=",".join(DEFAULT_CHANNEL_NAMES),
        help="Comma-separated input channel names.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image, profile = read_array(args.image, return_profile=True)
    channel_names = [name.strip() for name in args.channel_names.split(",") if name.strip()]
    class_map = classify_index_baseline(image, channel_names)
    profile = dict(profile)
    profile.update(count=1, dtype="uint8")
    write_array(args.output, class_map, profile=profile)


if __name__ == "__main__":
    main()

