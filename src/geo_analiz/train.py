from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from geo_analiz.config import load_config
from geo_analiz.data import ChangeDetectionDataset, SegmentationDataset
from geo_analiz.losses import ChangeDetectionLoss, SegmentationLoss
from geo_analiz.metrics import BinaryChangeMetrics, ConfusionMatrix
from geo_analiz.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train segmentation or change-detection model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataset(config: dict[str, Any], manifest: str, training: bool):
    data_config = config.get("data", {})
    common = {
        "manifest_path": manifest,
        "root": data_config.get("root"),
        "channel_names": data_config.get("channel_names"),
        "add_indices": bool(data_config.get("add_indices", True)),
        "patch_size": data_config.get("patch_size"),
        "training": training,
        "normalize": bool(data_config.get("normalize", True)),
        "channel_mean": data_config.get("channel_mean"),
        "channel_std": data_config.get("channel_std"),
    }
    if config.get("task") == "change_detection":
        return ChangeDetectionDataset(**common)
    return SegmentationDataset(**common)


def build_loss(config: dict[str, Any]):
    ignore_index = int(config.get("classes", {}).get("ignore_index", 255))
    loss_config = config.get("loss", {})
    if config.get("task") == "change_detection":
        return ChangeDetectionLoss(
            positive_weight=loss_config.get("positive_weight"),
            ignore_index=ignore_index,
            bce_weight=float(loss_config.get("bce_weight", 0.5)),
            dice_weight=float(loss_config.get("dice_weight", 0.5)),
        )
    return SegmentationLoss(
        class_weights=loss_config.get("class_weights"),
        ignore_index=ignore_index,
        ce_weight=float(loss_config.get("ce_weight", 0.5)),
        dice_weight=float(loss_config.get("dice_weight", 0.5)),
    )


def train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    task: str,
    amp: bool,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for batch in tqdm(loader, desc="train", leave=False):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            if task == "change_detection":
                early = batch["early_image"].to(device, non_blocking=True)
                late = batch["late_image"].to(device, non_blocking=True)
                target = batch["mask"].to(device, non_blocking=True)
                logits = model(early, late)
            else:
                image = batch["image"].to(device, non_blocking=True)
                target = batch["mask"].to(device, non_blocking=True)
                logits = model(image)
            loss = criterion(logits, target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch_size = int(target.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def validate(model, loader, criterion, device, task: str, amp: bool, ignore_index: int, num_classes: int):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    metrics = BinaryChangeMetrics(ignore_index=ignore_index) if task == "change_detection" else None
    confusion = None if task == "change_detection" else ConfusionMatrix(num_classes, ignore_index)

    for batch in tqdm(loader, desc="val", leave=False):
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            if task == "change_detection":
                early = batch["early_image"].to(device, non_blocking=True)
                late = batch["late_image"].to(device, non_blocking=True)
                target = batch["mask"].to(device, non_blocking=True)
                logits = model(early, late)
            else:
                image = batch["image"].to(device, non_blocking=True)
                target = batch["mask"].to(device, non_blocking=True)
                logits = model(image)
            loss = criterion(logits, target)
        batch_size = int(target.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size
        if task == "change_detection":
            metrics.update(logits, target)
        else:
            confusion.update(logits, target)

    summary = metrics.summary() if task == "change_detection" else confusion.summary().__dict__
    summary["loss"] = total_loss / max(total_samples, 1)
    return summary


def save_checkpoint(path: Path, model, optimizer, epoch: int, config: dict[str, Any], score: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "config": config,
            "score": score,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    train_config = config.setdefault("train", {})
    if args.epochs is not None:
        train_config["epochs"] = args.epochs
    if args.batch_size is not None:
        train_config["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        train_config["learning_rate"] = args.learning_rate

    seed_everything(int(config.get("seed", 42)))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    task = str(config.get("task", "segmentation"))
    ignore_index = int(config.get("classes", {}).get("ignore_index", 255))
    num_classes = int(config.get("model", {}).get("num_classes", 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(train_config.get("amp", True) and device.type == "cuda")

    train_dataset = build_dataset(config, args.train_manifest, training=True)
    val_dataset = build_dataset(config, args.val_manifest, training=False)
    batch_size = int(train_config.get("batch_size", 8))
    num_workers = int(config.get("data", {}).get("num_workers", 2))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(config).to(device)
    criterion = build_loss(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config.get("learning_rate", 1e-4)),
        weight_decay=float(train_config.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(train_config.get("epochs", 100)),
    )
    scaler = torch.amp.GradScaler(enabled=amp)

    best_score = -float("inf")
    patience = int(train_config.get("early_stopping_patience", 18))
    stale_epochs = 0
    history_path = output_dir / "history.jsonl"

    for epoch in range(1, int(train_config.get("epochs", 100)) + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device, task, amp)
        val_summary = validate(model, val_loader, criterion, device, task, amp, ignore_index, num_classes)
        scheduler.step()

        score = float(val_summary["f1"] if task == "change_detection" else val_summary["macro_iou"])
        row = {"epoch": epoch, "train_loss": train_loss, "val": val_summary, "lr": scheduler.get_last_lr()[0]}
        with history_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")

        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={val_summary['loss']:.4f} score={score:.4f}"
        )

        save_checkpoint(output_dir / "last.pt", model, optimizer, epoch, config, score)
        if score > best_score:
            best_score = score
            stale_epochs = 0
            save_checkpoint(output_dir / "best.pt", model, optimizer, epoch, config, score)
        else:
            stale_epochs += 1

        if epoch % int(train_config.get("save_every", 10)) == 0:
            save_checkpoint(output_dir / f"epoch_{epoch:04d}.pt", model, optimizer, epoch, config, score)

        if stale_epochs >= patience:
            print(f"Early stopping after {stale_epochs} stale epochs.")
            break


if __name__ == "__main__":
    main()

