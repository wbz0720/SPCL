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
from losses import cross_view_contrastive_loss
from models import SPCL
from physical_targets import delta_distance_profile, delta_energy_envelope
from utils import AverageMeter, append_csv, save_json, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("SPCL unsupervised pre-training")

    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", default=None)
    parser.add_argument("--save_dir", required=True)

    parser.add_argument("--waveform_len", type=int, default=72_000)
    parser.add_argument("--cir_d", type=int, default=480)
    parser.add_argument("--cir_t", type=int, default=149)
    parser.add_argument("--waveform_target_dim", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=256)

    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--lambda_contrastive", type=float, default=1.0)
    parser.add_argument("--lambda_reconstruction", type=float, default=0.5)

    parser.add_argument("--disable_wave_to_cir", action="store_true")
    parser.add_argument("--disable_cir_to_wave", action="store_true")
    parser.add_argument("--disable_reconstruction", action="store_true")
    parser.add_argument("--disable_wave_reconstruction", action="store_true")
    parser.add_argument("--disable_cir_reconstruction", action="store_true")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--save_every", type=int, default=0)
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
        drop_last=training,
    )


def compute_losses(
    model: SPCL,
    batch: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    waveform = batch["waveform"].to(device, non_blocking=True)
    cir = batch["cir"].to(device, non_blocking=True)

    outputs = model(waveform, cir)

    use_wave_to_cir = not args.disable_wave_to_cir
    use_cir_to_wave = not args.disable_cir_to_wave
    use_reconstruction = not args.disable_reconstruction
    use_wave_reconstruction = (
        use_reconstruction and not args.disable_wave_reconstruction
    )
    use_cir_reconstruction = (
        use_reconstruction and not args.disable_cir_reconstruction
    )

    has_active_objective = any(
        [
            use_wave_to_cir,
            use_cir_to_wave,
            use_wave_reconstruction,
            use_cir_reconstruction,
        ]
    )
    if not has_active_objective:
        raise ValueError("At least one pre-training objective must be enabled")

    contrastive = cross_view_contrastive_loss(
        outputs["z_wave"],
        outputs["z_cir"],
        temperature=args.temperature,
        use_wave_to_cir=use_wave_to_cir,
        use_cir_to_wave=use_cir_to_wave,
    )

    zero = waveform.new_zeros(())
    loss_wave_reconstruction = zero
    loss_cir_reconstruction = zero

    if use_wave_reconstruction:
        waveform_target = delta_energy_envelope(
            waveform,
            num_windows=args.waveform_target_dim,
        )
        loss_wave_reconstruction = F.mse_loss(
            outputs["waveform_target_pred"],
            waveform_target,
        )

    if use_cir_reconstruction:
        cir_target = delta_distance_profile(cir)
        loss_cir_reconstruction = F.mse_loss(
            outputs["cir_target_pred"],
            cir_target,
        )

    loss_reconstruction = (
        loss_wave_reconstruction + loss_cir_reconstruction
    )

    total_loss = (
        args.lambda_contrastive * contrastive["loss"]
        + args.lambda_reconstruction * loss_reconstruction
    )

    stats = {
        "loss": total_loss,
        "loss_contrastive": contrastive["loss"],
        "loss_wave_to_cir": contrastive["loss_wave_to_cir"],
        "loss_cir_to_wave": contrastive["loss_cir_to_wave"],
        "loss_reconstruction": loss_reconstruction,
        "loss_wave_reconstruction": loss_wave_reconstruction,
        "loss_cir_reconstruction": loss_cir_reconstruction,
        "retrieval_accuracy": contrastive["retrieval_accuracy"],
        "accuracy_wave_to_cir": contrastive["accuracy_wave_to_cir"],
        "accuracy_cir_to_wave": contrastive["accuracy_cir_to_wave"],
    }
    return total_loss, stats


def run_epoch(
    model: SPCL,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    args: argparse.Namespace,
    training: bool,
) -> dict[str, float]:
    model.train(training)

    meter_names = [
        "loss",
        "loss_contrastive",
        "loss_wave_to_cir",
        "loss_cir_to_wave",
        "loss_reconstruction",
        "loss_wave_reconstruction",
        "loss_cir_reconstruction",
        "retrieval_accuracy",
        "accuracy_wave_to_cir",
        "accuracy_cir_to_wave",
    ]
    meters = {name: AverageMeter() for name in meter_names}

    description = "Train" if training else "Val"
    progress = tqdm(loader, desc=description, leave=False)

    for batch in progress:
        batch_size = batch["waveform"].size(0)

        if training:
            optimizer.zero_grad(set_to_none=True)

        amp_enabled = args.amp and device.type == "cuda"
        with autocast(device_type=device.type, enabled=amp_enabled):
            loss, stats = compute_losses(model, batch, args, device)

        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

        for name, value in stats.items():
            meters[name].update(value.detach().item(), batch_size)

        progress.set_postfix(
            loss=f"{meters['loss'].average:.4f}",
            retrieval=f"{meters['retrieval_accuracy'].average:.4f}",
        )

    return {name: meter.average for name, meter in meters.items()}


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    save_dir = Path(args.save_dir)
    checkpoint_dir = save_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_json(vars(args), save_dir / "config.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(args.train_csv, args, training=True)
    val_loader = None
    if args.val_csv:
        val_loader = make_loader(args.val_csv, args, training=False)

    model = SPCL(
        embedding_dim=args.embedding_dim,
        waveform_target_dim=args.waveform_target_dim,
        cir_distance_bins=args.cir_d,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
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

    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        train_stats = run_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            args,
            training=True,
        )

        val_stats = {}
        if val_loader is not None:
            with torch.no_grad():
                val_stats = run_epoch(
                    model,
                    val_loader,
                    optimizer,
                    scaler,
                    device,
                    args,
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

        append_csv(row, save_dir / "train_log.csv")
        writer.add_scalar("lr", scheduler.get_last_lr()[0], epoch)

        selection_loss = val_stats.get("loss", train_stats["loss"])
        is_best = selection_loss < best_loss
        best_loss = min(best_loss, selection_loss)

        checkpoint = {
            "epoch": epoch,
            "args": vars(args),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_loss": best_loss,
        }
        torch.save(checkpoint, checkpoint_dir / "last.pt")

        if is_best:
            torch.save(checkpoint, checkpoint_dir / "best.pt")

        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(
                checkpoint,
                checkpoint_dir / f"epoch_{epoch}.pt",
            )

        message = (
            f"Epoch {epoch:03d}: "
            f"train_loss={train_stats['loss']:.4f}"
        )
        if val_stats:
            message += (
                f" val_loss={val_stats['loss']:.4f}"
                f" val_retrieval={val_stats['retrieval_accuracy']:.4f}"
            )
        print(f"{message} best_loss={best_loss:.4f}")

    writer.close()


if __name__ == "__main__":
    main()
