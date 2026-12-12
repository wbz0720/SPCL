from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset_csv import WaveCIRCSVDataset
from models import DownstreamClassifier, SPCL
from utils import AverageMeter, append_csv, save_json, seed_everything
from utils import top1_accuracy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("SPCL downstream evaluation")

    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--test_csv", default=None)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--save_dir", required=True)

    parser.add_argument("--waveform_len", type=int, default=72_000)
    parser.add_argument("--cir_d", type=int, default=480)
    parser.add_argument("--cir_t", type=int, default=149)
    parser.add_argument("--waveform_target_dim", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=256)

    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    return parser.parse_args()


def make_loader(
    csv_path: str,
    args: argparse.Namespace,
    training: bool,
) -> DataLoader:
    dataset = WaveCIRCSVDataset(
        csv_path,
        waveform_len=args.waveform_len,
        cir_shape=(args.cir_d, args.cir_t),
    )

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )


def load_pretrained(backbone: SPCL, checkpoint_path: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model", checkpoint)

    missing, unexpected = backbone.load_state_dict(
        state_dict,
        strict=False,
    )

    print(f"Loaded pretrained model: {checkpoint_path}")
    if missing:
        print(f"Missing keys: {missing}")
    if unexpected:
        print(f"Unexpected keys: {unexpected}")


def run_epoch(
    model: DownstreamClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    amp: bool,
    training: bool,
) -> dict[str, float]:
    model.classifier.train(training)
    model.backbone.eval()

    loss_meter = AverageMeter()
    accuracy_meter = AverageMeter()

    description = "Train" if training else "Eval"
    progress = tqdm(loader, desc=description, leave=False)

    for batch in progress:
        waveform = batch["waveform"].to(device, non_blocking=True)
        cir = batch["cir"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        batch_size = labels.size(0)

        if training:
            optimizer.zero_grad(set_to_none=True)

        amp_enabled = amp and device.type == "cuda"
        with autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(waveform, cir)
            loss = F.cross_entropy(logits, labels)

        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.classifier.parameters(),
                max_norm=5.0,
            )
            scaler.step(optimizer)
            scaler.update()

        accuracy = top1_accuracy(logits.detach(), labels)
        loss_meter.update(loss.detach().item(), batch_size)
        accuracy_meter.update(accuracy.detach().item(), batch_size)

        progress.set_postfix(
            loss=f"{loss_meter.average:.4f}",
            accuracy=f"{accuracy_meter.average:.4f}",
        )

    return {
        "loss": loss_meter.average,
        "accuracy": accuracy_meter.average,
    }


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    save_dir = Path(args.save_dir)
    checkpoint_dir = save_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_json(vars(args), save_dir / "config.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = make_loader(args.train_csv, args, training=True)
    val_loader = make_loader(args.val_csv, args, training=False)
    test_loader = None
    if args.test_csv:
        test_loader = make_loader(args.test_csv, args, training=False)

    backbone = SPCL(
        embedding_dim=args.embedding_dim,
        waveform_target_dim=args.waveform_target_dim,
        cir_distance_bins=args.cir_d,
    )
    load_pretrained(backbone, args.pretrained)

    model = DownstreamClassifier(
        backbone=backbone,
        num_classes=args.num_classes,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    amp_enabled = args.amp and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=amp_enabled)
    writer = SummaryWriter(save_dir / "tensorboard")

    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        train_stats = run_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            args.amp,
            training=True,
        )

        with torch.no_grad():
            val_stats = run_epoch(
                model,
                val_loader,
                optimizer,
                scaler,
                device,
                args.amp,
                training=False,
            )

            test_stats = {}
            if test_loader is not None:
                test_stats = run_epoch(
                    model,
                    test_loader,
                    optimizer,
                    scaler,
                    device,
                    args.amp,
                    training=False,
                )

        scheduler.step()

        row = {
            "epoch": epoch,
            "time_sec": round(time.time() - start_time, 2),
            "lr": scheduler.get_last_lr()[0],
        }

        for name, value in train_stats.items():
            row[f"train_{name}"] = value
            writer.add_scalar(f"train/{name}", value, epoch)

        for name, value in val_stats.items():
            row[f"val_{name}"] = value
            writer.add_scalar(f"val/{name}", value, epoch)

        for name, value in test_stats.items():
            row[f"test_{name}"] = value
            writer.add_scalar(f"test/{name}", value, epoch)

        append_csv(row, save_dir / "train_log.csv")
        writer.add_scalar("lr", scheduler.get_last_lr()[0], epoch)

        is_best = val_stats["accuracy"] > best_accuracy
        best_accuracy = max(best_accuracy, val_stats["accuracy"])

        checkpoint = {
            "epoch": epoch,
            "args": vars(args),
            "classifier": model.classifier.state_dict(),
            "best_val_accuracy": best_accuracy,
        }
        torch.save(checkpoint, checkpoint_dir / "last.pt")

        if is_best:
            torch.save(checkpoint, checkpoint_dir / "best.pt")

        message = (
            f"Epoch {epoch:03d}: "
            f"train_acc={train_stats['accuracy']:.4f} "
            f"val_acc={val_stats['accuracy']:.4f}"
        )
        if test_stats:
            message += f" test_acc={test_stats['accuracy']:.4f}"
        print(f"{message} best_val_acc={best_accuracy:.4f}")

    writer.close()


if __name__ == "__main__":
    main()
