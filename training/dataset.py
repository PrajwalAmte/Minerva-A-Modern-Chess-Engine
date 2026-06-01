"""
training/dataset.py — Phase 6b: PyTorch Dataset

Memory-mapped PyTorch Dataset backed by a feature .bin file produced by
features.py.  The entire file is accessed via numpy memmap — no data is
loaded into RAM at construction time, so datasets of 13+ GB (100M records
× 136 bytes) are handled without issue.

Record layout (mirrors features.py RECORD_DTYPE, 136 bytes each):
  white_features  uint16[32]  - active HalfKP indices; 0xFFFF = empty slot
  black_features  uint16[32]  - active HalfKP indices; 0xFFFF = empty slot
  score           float32     - centipawns, White-perspective
  result          float32     - 1.0=white win, 0.5=draw, 0.0=black win

Usage:
    from training.dataset import HalfKPDataset
    from torch.utils.data import DataLoader

    ds     = HalfKPDataset("data/features_2200.bin")
    loader = DataLoader(ds, batch_size=16_384, shuffle=True, num_workers=4)

    for batch in loader:
        white_idx = batch["white_features"]   # int32 tensor  [B, 32]
        black_idx = batch["black_features"]   # int32 tensor  [B, 32]
        score     = batch["score"]            # float32 tensor [B]
        result    = batch["result"]           # float32 tensor [B]
        # SENTINEL value for padding slots: 65535 (0xFFFF as int32)
        # Mask valid features with:  mask = white_idx != SENTINEL

SENTINEL = 65535  # 0xFFFF cast to int32; marks unused slots in the feature arrays
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

FEATURE_MAGIC   = b"MFTS"
FEATURE_HEADER  = "<4sIQ"
FEATURE_HDR_SZ  = 16

FEATURES_PER_SIDE = 32
SENTINEL          = 65535   # 0xFFFF — padding value for unused feature slots

RECORD_DTYPE = np.dtype([
    ("white_features", np.uint16, (FEATURES_PER_SIDE,)),
    ("black_features", np.uint16, (FEATURES_PER_SIDE,)),
    ("score",          np.float32),
    ("result",         np.float32),
])
assert RECORD_DTYPE.itemsize == 136


class HalfKPDataset(Dataset):
    """Memory-mapped dataset of HalfKP feature records.

    Supports integer indexing and slicing compatible with PyTorch's
    DataLoader (including shuffle=True and persistent_workers=True).

    Each __getitem__ returns a dict:
      white_features : int32 tensor [FEATURES_PER_SIDE]
          Active HalfKP indices for White's perspective; SENTINEL for padding.
      black_features : int32 tensor [FEATURES_PER_SIDE]
          Active HalfKP indices for Black's perspective; SENTINEL for padding.
      score          : float32 scalar tensor
          Position eval in centipawns, White-perspective (positive = white ahead).
      result         : float32 scalar tensor
          Game outcome: 1.0=white win, 0.5=draw, 0.0=black win.
    """

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Feature file not found: {path}")

        with open(path, "rb") as f:
            header = f.read(FEATURE_HDR_SZ)
        if len(header) < FEATURE_HDR_SZ:
            raise ValueError(f"Feature file too short: {path}")

        magic, version, count = struct.unpack(FEATURE_HEADER, header)
        if magic != FEATURE_MAGIC:
            raise ValueError(
                f"Bad feature file magic: {magic!r}  (expected {FEATURE_MAGIC!r})"
            )
        if version != 1:
            raise ValueError(f"Unsupported feature file version: {version}")

        self._count = int(count)
        self._path  = path

        # Open the memmap.  Records begin immediately after the 16-byte header.
        self._data = np.memmap(
            path,
            dtype=RECORD_DTYPE,
            mode="r",
            offset=FEATURE_HDR_SZ,
            shape=(self._count,),
        )

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self._data[idx]
        return {
            # uint16 → int32 so embedding lookups and comparisons work naturally.
            # int32 is sufficient: max valid index 40959, SENTINEL 65535, both < 2^31.
            "white_features": torch.from_numpy(
                rec["white_features"].astype(np.int32)
            ),
            "black_features": torch.from_numpy(
                rec["black_features"].astype(np.int32)
            ),
            "score":  torch.tensor(float(rec["score"]),  dtype=torch.float32),
            "result": torch.tensor(float(rec["result"]), dtype=torch.float32),
        }

    
    # Diagnostics
   

    def feature_count_stats(self, n_samples: int = 1_000) -> dict[str, float | int]:
        """Return mean and max active feature counts per side over a random sample.

        Useful for verifying that the dataset matches the expected ~30 features
        per perspective and that SENTINEL padding is correct.
        """
        indices = np.random.choice(self._count, min(n_samples, self._count), replace=False)
        white_counts: list[int] = []
        black_counts: list[int] = []

        for i in indices:
            rec = self._data[int(i)]
            white_counts.append(int(np.sum(rec["white_features"] != SENTINEL)))
            black_counts.append(int(np.sum(rec["black_features"] != SENTINEL)))

        return {
            "white_mean": float(np.mean(white_counts)),
            "white_max":  int(np.max(white_counts)),
            "black_mean": float(np.mean(black_counts)),
            "black_max":  int(np.max(black_counts)),
        }

    def score_stats(self, n_samples: int = 10_000) -> dict[str, float]:
        """Return mean and std of the score field over a random sample."""
        indices = np.random.choice(self._count, min(n_samples, self._count), replace=False)
        scores = np.array([float(self._data[int(i)]["score"]) for i in indices])
        return {
            "mean": float(np.mean(scores)),
            "std":  float(np.std(scores)),
            "min":  float(np.min(scores)),
            "max":  float(np.max(scores)),
        }

    def __repr__(self) -> str:
        return f"HalfKPDataset(path={self._path!r}, records={self._count:,})"
