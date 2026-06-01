#!/usr/bin/env python3
"""
training/train.py — Phase 6c: Training Loop

Train a HalfKPNet (model.py) on the feature dataset produced by features.py.
Produces a float32 checkpoint suitable for quantization in Phase 6d.

Loss:
    Predicted win probability:  p = sigmoid(output / NNUE_SCALE)
    WDL-smoothed target:        t = 0.5 * sigmoid(score_cp / NNUE_SCALE) + 0.5 * result
    Loss per sample:            MSE(p, t)
    (lambda = 0.5 mixes engine-eval signal with actual game outcome.)

Optimizer / LR:
    AdamW:  lr=1e-3, weight_decay=1e-4
    Schedule: CosineAnnealingLR over total training steps (T_max = steps_per_epoch * epochs)
    Gradient clipping: max norm 1.0

Checkpointing:
    Best-val-loss checkpoint overwritten as  <run_dir>/best.pt
    Per-epoch checkpoints saved as           <run_dir>/epoch_<N>.pt  (kept for resume)
    Final checkpoint saved as                weights_v0_f32.pt  in the run dir

Monitoring:
    Metrics CSV:  <run_dir>/metrics.csv   (epoch, train_loss, val_loss, lr)
    Loss plot:    <run_dir>/loss.png      (generated after final epoch)

Early stopping:
    Stops if val_loss does not improve for --patience epochs (default: 2).

Resume:
    Pass --resume <checkpoint.pt> to continue from a saved state.
    The checkpoint must have been saved by this script (contains optimizer + scheduler).

Usage:
    python train.py --data data/features_2200.bin --run-dir runs/v0
    python train.py --data data/features_2200.bin --run-dir runs/v1 --resume runs/v0/best.pt
    python train.py --help
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from dataset import HalfKPDataset
from model import HalfKPNet, NNUE_SCALE



# Loss


def wdl_target(score_cp: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
    """WDL-smoothed training target in [0, 1].

    t = 0.5 * sigmoid(score_cp / NNUE_SCALE) + 0.5 * result

    score_cp: float32 [B], White-perspective centipawns
    result:   float32 [B], 1.0=white win, 0.5=draw, 0.0=black win
    """
    return 0.5 * torch.sigmoid(score_cp / NNUE_SCALE) + 0.5 * result


def wdl_loss(output: torch.Tensor, score_cp: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
    """MSE between predicted win probability and WDL-smoothed target.

    output:   float32 [B], raw model output (White-perspective)
    score_cp: float32 [B], Stockfish eval in centipawns (White-perspective)
    result:   float32 [B], game result (White-perspective)
    """
    predicted = torch.sigmoid(output / NNUE_SCALE)
    target    = wdl_target(score_cp, result)
    return nn.functional.mse_loss(predicted, target)



# Training / evaluation steps


def train_epoch(
    model:     HalfKPNet,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    device:    torch.device,
    grad_clip: float,
) -> float:
    """Run one training epoch. Returns mean loss over all batches."""
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for batch in loader:
        white_idx = batch["white_features"].to(device)
        black_idx = batch["black_features"].to(device)
        score     = batch["score"].to(device)
        result    = batch["result"].to(device)

        optimizer.zero_grad(set_to_none=True)
        output = model(white_idx, black_idx)
        loss   = wdl_loss(output, score, result)
        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def eval_epoch(
    model:  HalfKPNet,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Run one validation epoch. Returns mean loss over all batches."""
    model.eval()
    total_loss = 0.0
    n_batches  = 0

    for batch in loader:
        white_idx = batch["white_features"].to(device)
        black_idx = batch["black_features"].to(device)
        score     = batch["score"].to(device)
        result    = batch["result"].to(device)

        output = model(white_idx, black_idx)
        loss   = wdl_loss(output, score, result)

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)



# Checkpoint helpers


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, val_loss: float) -> None:
    torch.save(
        {
            "epoch":      epoch,
            "val_loss":   val_loss,
            "model":      model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "scheduler":  scheduler.state_dict(),
        },
        path,
    )


def load_checkpoint(path: Path, model, optimizer, scheduler) -> tuple[int, float]:
    """Load checkpoint into model/optimizer/scheduler in-place.
    Returns (start_epoch, best_val_loss)."""
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"] + 1, ckpt["val_loss"]



# Plotting (optional; skipped gracefully if matplotlib is absent)


def plot_loss(csv_path: Path, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not found — skipping loss plot.", file=sys.stderr)
        return

    epochs, train_losses, val_losses = [], [], []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="train")
    plt.plot(epochs, val_losses,   label="val")
    plt.xlabel("Epoch")
    plt.ylabel("WDL MSE loss")
    plt.title("HalfKP Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Loss plot saved to {out_path}", file=sys.stderr)



# Entry point


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 6c: train HalfKPNet on a feature .bin dataset"
    )
    parser.add_argument(
        "--data", required=True,
        help="Feature .bin file from features.py",
    )
    parser.add_argument(
        "--run-dir", required=True,
        help="Directory to write checkpoints, metrics, and the final model",
    )
    parser.add_argument(
        "--epochs", type=int, default=10,
        help="Maximum training epochs (default: 10)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=16_384,
        help="Batch size (default: 16384)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Initial learning rate for AdamW (default: 1e-3)",
    )
    parser.add_argument(
        "--weight-decay", type=float, default=1e-4,
        help="AdamW weight decay (default: 1e-4)",
    )
    parser.add_argument(
        "--grad-clip", type=float, default=1.0,
        help="Gradient clipping max norm (default: 1.0)",
    )
    parser.add_argument(
        "--val-split", type=float, default=0.05,
        help="Fraction of dataset to hold out for validation (default: 0.05)",
    )
    parser.add_argument(
        "--patience", type=int, default=2,
        help="Early stopping: stop after this many epochs with no val improvement (default: 2)",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="DataLoader worker processes (default: 4)",
    )
    parser.add_argument(
        "--device", default="",
        help="Compute device: 'cpu', 'cuda', 'mps', or '' to auto-detect (default: auto)",
    )
    parser.add_argument(
        "--resume", default="",
        help="Path to a checkpoint .pt to resume training from",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Device selection
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}", file=sys.stderr)

    # Dataset + splits
    print(f"Loading dataset from {args.data} ...", file=sys.stderr)
    full_ds = HalfKPDataset(args.data)
    n_total = len(full_ds)
    n_val   = max(1, int(n_total * args.val_split))
    n_train = n_total - n_val
    train_ds, val_ds = random_split(
        full_ds,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"Train: {n_train:,}  Val: {n_val:,}", file=sys.stderr)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type != "cpu"),
        persistent_workers=(args.workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type != "cpu"),
        persistent_workers=(args.workers > 0),
    )

    # Model
    model = HalfKPNet().to(device)
    print(
        f"HalfKPNet  params={model.param_count():,}  "
        f"  FT_IN={40960}  L1={512}  L2={32}",
        file=sys.stderr,
    )

    # Optimizer + cosine LR schedule over ALL training steps
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_steps = args.epochs * len(train_loader)
    scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-5
    )

    start_epoch  = 0
    best_val     = math.inf
    no_improve   = 0

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            sys.exit(f"Resume checkpoint not found: {resume_path}")
        start_epoch, best_val = load_checkpoint(resume_path, model, optimizer, scheduler)
        print(f"Resumed from {resume_path}  (start_epoch={start_epoch}, best_val={best_val:.6f})",
              file=sys.stderr)

    # Metrics CSV
    csv_path = run_dir / "metrics.csv"
    csv_existed = csv_path.exists() and args.resume
    csv_file = open(csv_path, "a" if csv_existed else "w", newline="")
    csv_writer = csv.DictWriter(
        csv_file, fieldnames=["epoch", "train_loss", "val_loss", "lr", "epoch_secs"]
    )
    if not csv_existed:
        csv_writer.writeheader()

    best_ckpt = run_dir / "best.pt"

    try:
        for epoch in range(start_epoch, args.epochs):
            t_start = time.monotonic()
            current_lr = scheduler.get_last_lr()[0] if epoch > 0 else args.lr

            train_loss = train_epoch(
                model, train_loader, optimizer, scheduler, device, args.grad_clip
            )
            val_loss = eval_epoch(model, val_loader, device)
            elapsed  = time.monotonic() - t_start

            row = {
                "epoch":       epoch,
                "train_loss":  f"{train_loss:.6f}",
                "val_loss":    f"{val_loss:.6f}",
                "lr":          f"{current_lr:.2e}",
                "epoch_secs":  f"{elapsed:.1f}",
            }
            csv_writer.writerow(row)
            csv_file.flush()

            improved = val_loss < best_val
            marker   = "  *" if improved else ""
            print(
                f"epoch {epoch:3d}  "
                f"train={train_loss:.5f}  val={val_loss:.5f}  "
                f"lr={current_lr:.2e}  t={elapsed:.0f}s{marker}",
                file=sys.stderr,
            )

            # Save per-epoch checkpoint (for crash recovery + Phase 6e warm starts)
            epoch_ckpt = run_dir / f"epoch_{epoch:03d}.pt"
            save_checkpoint(epoch_ckpt, model, optimizer, scheduler, epoch, val_loss)

            if improved:
                best_val   = val_loss
                no_improve = 0
                save_checkpoint(best_ckpt, model, optimizer, scheduler, epoch, val_loss)
                # Also write a canonical float32 weight file (ready for quantize.py)
                torch.save(model.state_dict(), run_dir / "weights_v0_f32.pt")
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(
                        f"Early stopping: val_loss did not improve for {args.patience} epochs.",
                        file=sys.stderr,
                    )
                    break

    except KeyboardInterrupt:
        print("\nTraining interrupted — saving current state.", file=sys.stderr)
        save_checkpoint(run_dir / "interrupted.pt", model, optimizer, scheduler,
                        epoch, val_loss if 'val_loss' in dir() else float("inf"))

    finally:
        csv_file.close()

    # Final model file (regardless of whether best was recorded)
    if not (run_dir / "weights_v0_f32.pt").exists():
        torch.save(model.state_dict(), run_dir / "weights_v0_f32.pt")
        print(f"Saved weights to {run_dir / 'weights_v0_f32.pt'}", file=sys.stderr)

    print(f"Best val_loss: {best_val:.6f}  threshold: 0.055000", file=sys.stderr)
    if best_val < 0.055:
        print("MILESTONE: val_loss < 0.055 — model is ready for quantization.", file=sys.stderr)
    else:
        print("NOTE: val_loss >= 0.055 — consider more data or further training.", file=sys.stderr)

    # Loss plot
    plot_loss(csv_path, run_dir / "loss.png")


if __name__ == "__main__":
    main()
