"""
training/model.py — Phase 6c: HalfKP Network (float32)

Defines HalfKPNet — the float32 training-time version of the network that
will be quantized and exported to the C++ engine's MNUE binary format.

Architecture (mirrors nnue/nnue.h constants exactly):
  Input:   40,960 sparse HalfKP features per perspective
  FT:      Embedding(40960, 512) + bias → ClippedReLU [0, 1]  (per perspective)
  L1 cat:  concatenate [white_acc | black_acc] → 1,024 wide
  L2:      Linear(1024, 32) → ClippedReLU [0, 1]
  L3:      Linear(32, 1) → scalar (White-perspective, centipawn-scale)

Training vs inference ordering:
  This model always concatenates [white | black], producing a White-perspective
  centipawn score. The C++ engine currently orders [stm | opp] in nnue_forward.
  When quantize.py exports weights, it notes this change; the C++ engine applies
  a sign flip for Black-to-move positions: score = (stm==WHITE) ? raw : -raw.

ClippedReLU in float vs int:
  The C++ accumulator uses int16 and clamps to [0, 127].
  In float training we clamp to [0, 1].  The factor of 127 is absorbed into
  weight scaling during quantization (quantize.py).

Padding:
  Feature indices use SENTINEL=65535 (0xFFFF) for unused slots.
  HalfKPNet remaps SENTINEL → PADDING_IDX=NNUE_FT_IN (40960)
  and sets that embedding row to zero via padding_idx=PADDING_IDX.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Architecture constants — must stay in sync with nnue/nnue.h
NNUE_FT_IN  = 40960   # HalfKP features per perspective
NNUE_L1     = 512     # FT output neurons per perspective
NNUE_L2     = 32      # L2 hidden width
NNUE_SCALE  = 400.0   # centipawn scaling factor (mirror of C++ NNUE_SCALE)

SENTINEL    = 65535   # 0xFFFF — marks unused feature slots in the dataset
PADDING_IDX = NNUE_FT_IN  # Embedding row kept at zero; SENTINEL is remapped here


def clipped_relu(x: torch.Tensor) -> torch.Tensor:
    """Float analog of C++ int16 ClippedReLU(x, 0, 127). Clamps to [0, 1]."""
    return x.clamp(0.0, 1.0)


class HalfKPNet(nn.Module):
    """HalfKP network in float32 — training-time architecture.

    Forward call signature:
        output = model(white_features, black_features)
        output : float32 tensor of shape [B] — White-perspective score

    Args:
        white_features: int32 tensor [B, 32]  — HalfKP indices, SENTINEL for padding
        black_features: int32 tensor [B, 32]  — HalfKP indices, SENTINEL for padding

    Returns:
        Scalar score per sample, approximately in centipawns (White-perspective).
        Positive = White winning, negative = Black winning.
    """

    def __init__(self) -> None:
        super().__init__()

        # Feature transformer: one shared embedding for both perspectives.
        # Row PADDING_IDX (40960) is permanently zeroed by padding_idx.
        # SENTINEL inputs are remapped to PADDING_IDX before lookup.
        self.ft = nn.Embedding(
            NNUE_FT_IN + 1,  # +1 for the zero-padding row
            NNUE_L1,
            padding_idx=PADDING_IDX,
        )
        self.ft_bias = nn.Parameter(torch.zeros(NNUE_L1))

        # L2: takes the 1024-wide concatenated L1 activations
        self.l2 = nn.Linear(2 * NNUE_L1, NNUE_L2)

        # L3: single scalar output
        self.l3 = nn.Linear(NNUE_L2, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Small uniform init for FT; Kaiming for L2/L3."""
        nn.init.uniform_(self.ft.weight, -0.01, 0.01)
        with torch.no_grad():
            self.ft.weight[PADDING_IDX].zero_()  # ensure padding row stays zero
        nn.init.kaiming_uniform_(self.l2.weight, nonlinearity="relu")
        nn.init.zeros_(self.l2.bias)
        nn.init.kaiming_uniform_(self.l3.weight, nonlinearity="relu")
        nn.init.zeros_(self.l3.bias)

    def _accumulate(self, indices: torch.Tensor) -> torch.Tensor:
        """Sum FT embeddings for all active (non-sentinel) features.

        Args:
            indices: int32 tensor [B, FEATURES_PER_SIDE=32]
                     SENTINEL (65535) marks empty slots and contributes zero.

        Returns:
            float32 tensor [B, NNUE_L1]  — biased accumulator before ClippedReLU.
        """
        # Remap SENTINEL → PADDING_IDX so the embedding returns zero for padding.
        safe = torch.where(
            indices == SENTINEL,
            torch.full_like(indices, PADDING_IDX),
            indices,
        )
        # Embedding lookup + sum across the 32 slots: [B, 32, L1] → [B, L1]
        acc = self.ft(safe).sum(dim=1)
        return acc + self.ft_bias  # add bias once per perspective

    def forward(
        self,
        white_features: torch.Tensor,
        black_features: torch.Tensor,
    ) -> torch.Tensor:
        """Return White-perspective centipawn-scale scores for a batch.

        Concatenation order is always [white | black].  See module docstring
        for the note on inference-time sign flipping.
        """
        white_acc = self._accumulate(white_features)   # [B, L1]
        black_acc = self._accumulate(black_features)   # [B, L1]

        l1 = torch.cat([
            clipped_relu(white_acc),
            clipped_relu(black_acc),
        ], dim=1)  # [B, 2*L1]

        l2_out = clipped_relu(self.l2(l1))    # [B, L2]
        out = self.l3(l2_out).squeeze(1)      # [B]
        return out

    
    # Utilities
    

    def param_count(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def ft_weight(self) -> torch.Tensor:
        """Return the FT weight matrix, excluding the padding row."""
        return self.ft.weight[:NNUE_FT_IN]  # [NNUE_FT_IN, NNUE_L1]
