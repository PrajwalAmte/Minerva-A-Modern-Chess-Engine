#!/usr/bin/env python3
"""
training/train.py — M1 Mac Optimized Training

Optimized training pipeline for Apple Silicon (M1/M2/M3) with:
- MPS (Metal Performance Shaders) backend acceleration
- Memory-efficient batch sizes for unified memory
- Background training support with progress notifications
- External SSD dataset support
- Automatic checkpoint recovery
- Real-time progress monitoring
- Low CPU priority for background operation

Usage:
    # Start fresh training on external SSD
    python training/core/train.py --data features.bin --run-dir runs/main
    
    # Resume from checkpoint
    python training/core/train.py --data features.bin --run-dir runs/main --resume runs/main/last.pt
    
    # Background training with notifications (everything on external SSD)
    nohup python training/core/train.py --data features.bin --run-dir runs/main --notify > training.log 2>&1 &
    
    # Check previously trained model
    python training/core/train.py --inspect runs/main/best.pt
"""

import argparse
import csv
import json
import math
import os
import sys
import time
import signal
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# Set process priority for background operation
try:
    os.nice(10)  # Lower priority (higher nice value)
except (AttributeError, PermissionError):
    pass  # Not available on all systems

import queue
import threading

import numpy as np

from dataset import HalfKPDataset, SENTINEL
from model import HalfKPNet, NNUE_SCALE, SENTINEL


# M1-specific optimizations
class M1Config:
    """M1/M2/M3 Mac optimized configuration"""
    # Smaller batch sizes for unified memory
    DEFAULT_BATCH_SIZE = 8192  # Reduced from 16384
    DEFAULT_VAL_BATCH_SIZE = 16384
    
    # Fewer workers for M1 (efficiency cores)
    DEFAULT_WORKERS = 2
    
    # Memory management
    MPS_MEMORY_FRACTION = 0.8  # Use 80% of available unified memory
    
    # Progress update frequency
    LOG_INTERVAL = 100  # Log every N batches
    SAVE_INTERVAL = 500  # Save checkpoint every N batches
    
    @staticmethod
    def optimize_for_mps():
        """Apply M1-specific PyTorch optimizations"""
        # MPS optimizations
        if torch.backends.mps.is_available():
            os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'  # Disable MPS memory limit
            
    @staticmethod
    def get_device() -> torch.device:
        """Smart device selection for M1"""
        if torch.backends.mps.is_available():
            try:
                # Test MPS availability
                test = torch.zeros(1, device='mps')
                return torch.device('mps')
            except Exception as e:
                print(f"Warning: MPS available but test failed: {e}", file=sys.stderr)
                return torch.device('cpu')
        return torch.device('cpu')


# Notification system for background training
class NotificationManager:
    """Send system notifications for training milestones"""
    
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.use_osascript = sys.platform == 'darwin'
        
    def notify(self, title: str, message: str):
        """Send a system notification"""
        if not self.enabled:
            return
            
        if self.use_osascript:
            try:
                os.system(f'''osascript -e 'display notification "{message}" with title "{title}"' ''')
            except Exception:
                pass  # Fail silently
    
    def training_started(self, run_dir: str):
        self.notify("Minerva Training", f"Training started in {run_dir}")
    
    def epoch_complete(self, epoch: int, train_loss: float, val_loss: float):
        self.notify("Epoch Complete", f"Epoch {epoch}: train={train_loss:.6f} val={val_loss:.6f}")
    
    def training_complete(self, final_loss: float):
        self.notify("Training Complete", f"Final validation loss: {final_loss:.6f}")
    
    def checkpoint_saved(self, path: str):
        self.notify("Checkpoint Saved", f"Saved to {path}")


# Enhanced progress tracking
class ProgressTracker:
    """Track and display training progress"""
    
    def __init__(self, run_dir: Path, log_file: str = "progress.log"):
        self.run_dir = run_dir
        self.log_path = run_dir / log_file
        self.start_time = time.time()
        self.epoch_start = time.time()
        
    def log(self, message: str, to_console: bool = True):
        """Log message to file and optionally console"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_line = f"[{timestamp}] {message}"
        
        with open(self.log_path, 'a') as f:
            f.write(log_line + '\n')
        
        if to_console:
            print(log_line, file=sys.stderr)
    
    def start_epoch(self, epoch: int, total_epochs: int):
        """Mark epoch start"""
        self.epoch_start = time.time()
        self.log(f"Starting epoch {epoch}/{total_epochs}")
    
    def batch_progress(self, batch: int, total_batches: int, loss: float):
        """Log batch progress"""
        if batch % M1Config.LOG_INTERVAL == 0:
            pct = 100.0 * batch / total_batches
            elapsed = time.time() - self.epoch_start
            rate = batch / elapsed if elapsed > 0 else 0
            eta = (total_batches - batch) / rate if rate > 0 else 0
            
            self.log(
                f"  Batch {batch}/{total_batches} ({pct:.1f}%) | "
                f"Loss: {loss:.6f} | "
                f"Rate: {rate:.1f} batch/s | "
                f"ETA: {eta/60:.1f}m",
                to_console=(batch % (M1Config.LOG_INTERVAL * 5) == 0)  # Less frequent console
            )
    
    def epoch_complete(self, epoch: int, train_loss: float, val_loss: float, lr: float):
        """Log epoch completion"""
        epoch_time = time.time() - self.epoch_start
        total_time = time.time() - self.start_time
        
        self.log(
            f" Epoch {epoch} complete | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f} | "
            f"LR: {lr:.2e} | "
            f"Time: {epoch_time/60:.1f}m (total: {total_time/60:.1f}m)"
        )


# Loss functions (same as original)
# Weight on the search score in the training target (the rest is the game
# result).  Self-play results are reliable, but the search score carries far
# more information per position, so it gets the larger share.
SCORE_LAMBDA = 0.75


def wdl_target(score_cp: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
    """WDL-smoothed training target"""
    return SCORE_LAMBDA * torch.sigmoid(score_cp / NNUE_SCALE) + (1.0 - SCORE_LAMBDA) * result


# Export ranges (see utils/quantize.py): L2 weights are scaled by 64 into int8,
# L3 weights by NNUE_SCALE^2/127 into int16.  Keeping the float weights inside
# those ranges during training means quantization never clips them.
QL2 = 64.0
QL3 = float(NNUE_SCALE) ** 2 / 127.0


@torch.no_grad()
def clamp_for_quantization(model: HalfKPNet) -> None:
    model.l2.weight.clamp_(-127.0 / QL2, 127.0 / QL2)
    model.l3.weight.clamp_(-32767.0 / QL3, 32767.0 / QL3)


class FastLoader:
    """Batch loader over the memory-mapped feature file.

    The stock Dataset/DataLoader path builds one small tensor per sample in
    Python, which tops out far below the GPU's throughput.  This loader draws a
    whole batch with one fancy-index read (indices sorted for page locality)
    and prefetches on a background thread so the GPU never waits on data.
    """

    def __init__(self, data, indices: np.ndarray, batch_size: int, shuffle: bool,
                 drop_last: bool, seed: int = 0, prefetch: int = 6):
        self.data, self.indices = data, indices
        self.batch_size, self.shuffle, self.drop_last = batch_size, shuffle, drop_last
        self.prefetch = prefetch
        self._epoch = 0
        self._seed = seed

    def __len__(self) -> int:
        n = len(self.indices)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def _make(self, idx: np.ndarray) -> dict:
        idx = np.sort(idx)
        rec = self.data[idx]
        return {
            "us_features": torch.from_numpy(rec["us_features"].astype(np.int32)),
            "them_features": torch.from_numpy(rec["them_features"].astype(np.int32)),
            "score":  torch.from_numpy(np.ascontiguousarray(rec["score"])),
            "result": torch.from_numpy(np.ascontiguousarray(rec["result"])),
        }

    def __iter__(self):
        order = self.indices
        if self.shuffle:
            rng = np.random.default_rng(self._seed + self._epoch)
            order = order[rng.permutation(len(order))]
        self._epoch += 1
        n_batches = len(self)
        q: "queue.Queue" = queue.Queue(maxsize=self.prefetch)

        def producer():
            for b in range(n_batches):
                q.put(self._make(order[b * self.batch_size:(b + 1) * self.batch_size]))
            q.put(None)

        t = threading.Thread(target=producer, daemon=True)
        t.start()
        while True:
            item = q.get()
            if item is None:
                break
            yield item
        t.join()


def wdl_loss(output: torch.Tensor, score_cp: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
    """MSE between predicted win probability and WDL-smoothed target"""
    predicted = torch.sigmoid(output / NNUE_SCALE)
    target = wdl_target(score_cp, result)
    return nn.functional.mse_loss(predicted, target)


def mirror_files(idx: torch.Tensor) -> torch.Tensor:
    """Flip every feature left-to-right (file a <-> h) for the king and the piece.

    index = king_square * 640 + piece_kind * 64 + piece_square, and mirroring a
    square is file -> 7 - file.  Padding (SENTINEL) is left alone.  Exactly the
    same position seen in a mirror, which a chess evaluation should not tell
    apart (apart from castling rights, which the data does not record).
    """
    i = idx.long()
    king, rest = i // 640, i % 640
    kind, sq = rest // 64, rest % 64
    flip = lambda x: (x // 8) * 8 + (7 - x % 8)
    out = flip(king) * 640 + kind * 64 + flip(sq)
    return torch.where(idx == SENTINEL, idx.long(), out).to(idx.dtype)


def augment_mirror(us_idx: torch.Tensor, them_idx: torch.Tensor):
    """Mirror a random half of the batch."""
    pick = (torch.rand(us_idx.shape[0], device=us_idx.device) < 0.5).unsqueeze(1)
    return (torch.where(pick, mirror_files(us_idx), us_idx),
            torch.where(pick, mirror_files(them_idx), them_idx))


# Training functions with M1 optimizations
def train_epoch_m1(
    model: HalfKPNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    device: torch.device,
    grad_clip: float,
    progress: ProgressTracker,
    epoch: int,
    mirror: bool = False,
    val_every: int = 0,
    val_loader: Optional[DataLoader] = None,
) -> float:
    """Training epoch optimized for M1"""
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for batch_idx, batch in enumerate(loader):
        # Move to device
        us_idx = batch["us_features"].to(device, non_blocking=True)
        them_idx = batch["them_features"].to(device, non_blocking=True)
        score = batch["score"].to(device, non_blocking=True)
        result = batch["result"].to(device, non_blocking=True)
        
        if mirror:
            us_idx, them_idx = augment_mirror(us_idx, them_idx)

        # Forward pass
        optimizer.zero_grad(set_to_none=True)
        output = model(us_idx, them_idx)
        loss = wdl_loss(output, score, result)
        
        # Backward pass
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        clamp_for_quantization(model)
        
        # Track progress
        total_loss += loss.item()
        n_batches += 1
        
        # Log progress
        progress.batch_progress(batch_idx + 1, len(loader), loss.item())
        
        # MPS memory management (force synchronization periodically)
        if device.type == 'mps' and batch_idx % 100 == 0:
            torch.mps.synchronize()

        if val_every and val_loader is not None and (batch_idx + 1) % val_every == 0:
            v = eval_epoch_m1(model, val_loader, device, progress)
            progress.log(f"  Val @ batch {batch_idx + 1}: {v:.6f} (lr {optimizer.param_groups[0]['lr']:.2e})")
            model.train()
    
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def eval_epoch_m1(
    model: HalfKPNet,
    loader: DataLoader,
    device: torch.device,
    progress: ProgressTracker,
) -> float:
    """Validation epoch optimized for M1"""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    
    progress.log("  Running validation...")
    
    for batch in loader:
        us_idx = batch["us_features"].to(device, non_blocking=True)
        them_idx = batch["them_features"].to(device, non_blocking=True)
        score = batch["score"].to(device, non_blocking=True)
        result = batch["result"].to(device, non_blocking=True)
        
        output = model(us_idx, them_idx)
        loss = wdl_loss(output, score, result)
        
        total_loss += loss.item()
        n_batches += 1
    
    # Force MPS synchronization after validation
    if device.type == 'mps':
        torch.mps.synchronize()
    
    return total_loss / max(n_batches, 1)


# Checkpoint management
def save_checkpoint_m1(
    path: Path,
    model: HalfKPNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    val_loss: float,
    metadata: dict,
) -> None:
    """Save checkpoint with additional metadata"""
    checkpoint = {
        "epoch": epoch,
        "val_loss": val_loss,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "metadata": metadata,
        "timestamp": time.time(),
        "pytorch_version": torch.__version__,
    }
    
    # Atomic write (write to temp, then rename)
    temp_path = path.with_suffix('.tmp')
    torch.save(checkpoint, temp_path)
    temp_path.replace(path)


def load_checkpoint_m1(
    path: Path,
    model: HalfKPNet,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
) -> tuple[int, float, dict]:
    """Load checkpoint with compatibility checking"""
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    
    print(f"Loading checkpoint from {path}...", file=sys.stderr)
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    
    # Load model state
    model.load_state_dict(ckpt["model"])
    
    # Load optimizer/scheduler if provided
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    
    epoch = ckpt.get("epoch", 0)
    val_loss = ckpt.get("val_loss", float('inf'))
    metadata = ckpt.get("metadata", {})
    
    print(f" Loaded checkpoint: epoch={epoch}, val_loss={val_loss:.6f}", file=sys.stderr)
    
    return epoch + 1, val_loss, metadata


def inspect_checkpoint(path: Path) -> None:
    """Inspect a checkpoint file and print details"""
    if not path.exists():
        print(f"Error: Checkpoint not found: {path}", file=sys.stderr)
        sys.exit(1)
    
    print(f"\n=== Inspecting Checkpoint: {path} ===\n")
    
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    
    print(f"Epoch: {ckpt.get('epoch', 'N/A')}")
    print(f"Validation Loss: {ckpt.get('val_loss', 'N/A')}")
    print(f"PyTorch Version: {ckpt.get('pytorch_version', 'N/A')}")
    
    if 'timestamp' in ckpt:
        ts = ckpt['timestamp']
        print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts))}")
    
    if 'metadata' in ckpt:
        print(f"\nMetadata:")
        for key, value in ckpt['metadata'].items():
            print(f"  {key}: {value}")
    
    if 'model' in ckpt:
        state = ckpt['model']
        print(f"\nModel State Dict Keys: {len(state)} layers")
        total_params = sum(p.numel() for p in state.values())
        print(f"Total Parameters: {total_params:,}")
        
        # Show layer shapes
        print("\nLayer Shapes:")
        for name, param in state.items():
            print(f"  {name}: {tuple(param.shape)}")
    
    print()


# Main training function
def main() -> None:
    parser = argparse.ArgumentParser(
        description="M1-optimized NNUE training for Minerva",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    
    # Data and output
    parser.add_argument("--data", help="Feature .bin file from datagen")
    parser.add_argument("--run-dir", help="Directory for checkpoints and logs")
    
    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=10, help="Maximum epochs (default: 10)")
    parser.add_argument("--batch-size", type=int, default=M1Config.DEFAULT_BATCH_SIZE,
                       help=f"Batch size (default: {M1Config.DEFAULT_BATCH_SIZE} for M1)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay (default: 1e-4)")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping (default: 1.0)")
    parser.add_argument("--val-split", type=float, default=0.01, help="Validation split (default: 0.01)")
    parser.add_argument("--score-lambda", type=float, default=0.75,
                       help="Weight of the search score vs game result in the target (default: 0.75)")
    parser.add_argument("--mirror", action="store_true",
                        help="Augment: flip a random half of each batch left-to-right")
    parser.add_argument("--max-train", type=int, default=0,
                        help="Use only the first N training positions (quick experiments)")
    parser.add_argument("--val-every", type=int, default=0,
                        help="Also validate every N batches (0 = once per epoch)")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience (default: 3)")
    parser.add_argument("--workers", type=int, default=M1Config.DEFAULT_WORKERS,
                       help=f"DataLoader workers (default: {M1Config.DEFAULT_WORKERS} for M1)")
    
    # Device and performance
    parser.add_argument("--device", default="", help="Device: 'mps', 'cpu', or '' for auto (default: auto)")
    parser.add_argument("--no-mps", action="store_true", help="Disable MPS even if available")
    
    # Checkpointing and resume
    parser.add_argument("--resume", default="", help="Resume from checkpoint")
    parser.add_argument("--inspect", help="Inspect a checkpoint file and exit")
    parser.add_argument("--auto-resume", action="store_true",
                       help="Automatically resume from last.pt if it exists")
    
    # Background training
    parser.add_argument("--notify", action="store_true", help="Enable system notifications")
    parser.add_argument("--save-freq", type=int, default=1, help="Save checkpoint every N epochs (default: 1)")
    
    args = parser.parse_args()
    
    # Inspect mode
    if args.inspect:
        inspect_checkpoint(Path(args.inspect))
        return
    
    # Validate required arguments
    if not args.data or not args.run_dir:
        parser.error("--data and --run-dir are required (or use --inspect)")
    
    # Setup
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize systems
    M1Config.optimize_for_mps()
    notifier = NotificationManager(args.notify)
    progress = ProgressTracker(run_dir)
    
    # Device selection
    if args.no_mps:
        device = torch.device('cpu')
    elif args.device:
        device = torch.device(args.device)
    else:
        device = M1Config.get_device()
    
    progress.log(f"=== Minerva NNUE Training (M1 Optimized) ===")
    progress.log(f"Device: {device} | PyTorch: {torch.__version__}")
    progress.log(f"Run directory: {run_dir}")
    
    # Dataset
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Dataset not found: {data_path}", file=sys.stderr)
        sys.exit(1)
    
    progress.log(f"Loading dataset from {data_path}...")
    full_ds = HalfKPDataset(str(data_path))
    n_total = len(full_ds)
    n_val = max(1, int(n_total * args.val_split))
    n_train = n_total - n_val
    
    global SCORE_LAMBDA
    SCORE_LAMBDA = args.score_lambda
    progress.log(f"Target = {SCORE_LAMBDA:.2f} * sigmoid(score/{NNUE_SCALE:.0f}) + {1-SCORE_LAMBDA:.2f} * result")

    # Positions of one game sit next to each other, so validate on the tail of
    # the file: a random split would share games with the training set.
    train_idx, val_idx = np.arange(n_train), np.arange(n_train, n_total)
    if args.max_train:
        train_idx = train_idx[:args.max_train]
        progress.log(f"Using only the first {len(train_idx):,} training positions")

    progress.log(f"Dataset: {n_total:,} positions | Train: {n_train:,} | Val: {n_val:,}")

    train_loader = FastLoader(full_ds._data, train_idx, args.batch_size,
                              shuffle=True, drop_last=True, seed=1234)
    val_loader = FastLoader(full_ds._data, val_idx, M1Config.DEFAULT_VAL_BATCH_SIZE,
                            shuffle=False, drop_last=False)

    progress.log(f"Batches per epoch: {len(train_loader)} train, {len(val_loader)} val")
    
    # Model
    model = HalfKPNet().to(device)
    progress.log(f"Model: HalfKPNet | Parameters: {model.param_count():,}")
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-5
    )
    
    # Resume handling
    start_epoch = 0
    best_val = float('inf')
    metadata = {
        "data_path": str(data_path),
        "n_positions": n_total,
        "architecture": "HalfKP",
        "device": str(device),
    }
    
    resume_path = None
    if args.resume:
        resume_path = Path(args.resume)
    elif args.auto_resume:
        auto_path = run_dir / "last.pt"
        if auto_path.exists():
            resume_path = auto_path
            progress.log(f"Auto-resuming from {auto_path}")
    
    if resume_path:
        start_epoch, last_val, loaded_meta = load_checkpoint_m1(
            resume_path, model, optimizer, scheduler
        )
        metadata.update(loaded_meta)
        best_val = metadata.get("best_val", last_val)
    
    # Metrics CSV
    csv_path = run_dir / "metrics.csv"
    csv_existed = csv_path.exists() and resume_path
    csv_file = open(csv_path, "a" if csv_existed else "w", newline="")
    csv_writer = csv.DictWriter(
        csv_file, fieldnames=["epoch", "train_loss", "val_loss", "lr", "epoch_secs", "timestamp"]
    )
    if not csv_existed:
        csv_writer.writeheader()
    
    # Signal handling for graceful shutdown
    interrupted = False
    def signal_handler(sig, frame):
        nonlocal interrupted
        interrupted = True
        progress.log("⚠ Interrupt received, will save checkpoint after current epoch...")
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Notify training start
    notifier.training_started(str(run_dir))
    
    # Training loop
    no_improve = metadata.get("no_improve", 0)
    train_loader._epoch = start_epoch
    
    try:
        for epoch in range(start_epoch, args.epochs):
            if interrupted:
                break
            
            progress.start_epoch(epoch + 1, args.epochs)
            
            # Train
            train_loss = train_epoch_m1(
                model, train_loader, optimizer, scheduler,
                device, args.grad_clip, progress, epoch + 1,
                mirror=args.mirror, val_every=args.val_every, val_loader=val_loader
            )
            
            # Validate
            val_loss = eval_epoch_m1(model, val_loader, device, progress)
            
            # Learning rate
            current_lr = optimizer.param_groups[0]['lr']
            
            # Log
            epoch_time = time.time() - progress.epoch_start
            progress.epoch_complete(epoch + 1, train_loss, val_loss, current_lr)
            
            csv_writer.writerow({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": current_lr,
                "epoch_secs": epoch_time,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            csv_file.flush()
            
            # Notify epoch complete
            notifier.epoch_complete(epoch + 1, train_loss, val_loss)
            
            # Save checkpoints
            improved = val_loss < best_val
            if improved:
                best_val, no_improve = val_loss, 0
            else:
                no_improve += 1
            metadata.update(best_val=best_val, no_improve=no_improve)

            if (epoch + 1) % args.save_freq == 0:
                last_path = run_dir / "last.pt"
                save_checkpoint_m1(last_path, model, optimizer, scheduler,
                                 epoch, val_loss, metadata)
                progress.log(f"  Saved checkpoint: {last_path}")

            # Best model, with the score range it can actually produce
            with torch.no_grad():
                w, b = model.l3.weight[0], model.l3.bias[0]
                lo = (b + w.clamp(max=0).sum()).item() * NNUE_SCALE
                hi = (b + w.clamp(min=0).sum()).item() * NNUE_SCALE
            progress.log(f"  Output range: {lo:+.0f} to {hi:+.0f} cp")
            if improved:
                best_path = run_dir / "best.pt"
                save_checkpoint_m1(best_path, model, optimizer, scheduler,
                                 epoch, val_loss, metadata)
                progress.log(f"   New best model! Val loss: {val_loss:.6f}")
                notifier.checkpoint_saved(str(best_path))
            elif no_improve >= args.patience:
                progress.log(f"Early stopping: no improvement for {args.patience} epochs")
                break
        
        # Training complete
        progress.log("\n=== Training Complete ===")
        progress.log(f"Best validation loss: {best_val:.6f}")
        notifier.training_complete(best_val)
        
        # Save final checkpoint
        final_path = run_dir / "final.pt"
        save_checkpoint_m1(final_path, model, optimizer, scheduler,
                         args.epochs, best_val, metadata)
        progress.log(f"Final checkpoint saved: {final_path}")
        
    except Exception as e:
        progress.log(f"⚠ Training failed with error: {e}")
        raise
    finally:
        csv_file.close()
        progress.log(f"Total training time: {(time.time() - progress.start_time) / 3600:.2f} hours")


if __name__ == "__main__":
    main()
