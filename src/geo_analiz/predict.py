from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from geo_analiz.features.indices import append_default_indices
from geo_analiz.io import read_array, write_array
from geo_analiz.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiled semantic segmentation inference.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True, help="Class-map output path.")
    parser.add_argument("--prob-output", default=None, help="Optional probability raster output path.")
    parser.add_argument("--tile-size", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    return parser.parse_args()


def _tile_starts(size: int, tile_size: int, stride: int) -> list[int]:
    if size <= tile_size:
        return [0]
    starts = list(range(0, size - tile_size + 1, stride))
    if starts[-1] != size - tile_size:
        starts.append(size - tile_size)
    return starts


@torch.no_grad()
def tiled_predict(
    model,
    image: np.ndarray,
    device: torch.device,
    tile_size: int,
    overlap: int,
    num_classes: int,
) -> np.ndarray:
    model.eval()
    channels, height, width = image.shape
    pad_height = max(0, tile_size - height)
    pad_width = max(0, tile_size - width)
    if pad_height or pad_width:
        image = np.pad(image, ((0, 0), (0, pad_height), (0, pad_width)), mode="reflect")
    _, padded_height, padded_width = image.shape
    stride = max(1, tile_size - overlap)
    probs_sum = np.zeros((num_classes, padded_height, padded_width), dtype=np.float32)
    counts = np.zeros((1, padded_height, padded_width), dtype=np.float32)

    for top in _tile_starts(padded_height, tile_size, stride):
        for left in _tile_starts(padded_width, tile_size, stride):
            tile = image[:, top : top + tile_size, left : left + tile_size]
            tensor = torch.from_numpy(tile[None]).float().to(device)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            probs_sum[:, top : top + tile_size, left : left + tile_size] += probs
            counts[:, top : top + tile_size, left : left + tile_size] += 1

    probs = probs_sum / np.maximum(counts, 1)
    return probs[:, :height, :width]


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]
    model_config = config.get("model", {})
    if model_config.get("name", "unet") != "unet":
        raise ValueError("predict currently supports semantic UNet checkpoints.")

    image, profile = read_array(args.image, return_profile=True)
    data_config = config.get("data", {})
    channel_names = data_config.get("channel_names")
    if data_config.get("add_indices", True):
        image, _ = append_default_indices(image, channel_names)
    image = np.nan_to_num(image.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"])

    predict_config = config.get("predict", {})
    tile_size = int(args.tile_size or predict_config.get("tile_size", 512))
    overlap = int(args.overlap or predict_config.get("overlap", 64))
    num_classes = int(model_config.get("num_classes", 4))
    probs = tiled_predict(model, image, device, tile_size, overlap, num_classes)
    class_map = np.argmax(probs, axis=0).astype(np.uint8)

    class_profile = dict(profile)
    class_profile.update(count=1, dtype="uint8")
    write_array(args.output, class_map, profile=class_profile)
    if args.prob_output:
        prob_profile = dict(profile)
        prob_profile.update(count=num_classes, dtype="float32")
        write_array(Path(args.prob_output), probs.astype(np.float32), profile=prob_profile)


if __name__ == "__main__":
    main()

