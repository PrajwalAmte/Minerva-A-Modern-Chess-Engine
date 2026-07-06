#!/usr/bin/env python3
"""
training/quantize.py — Phase 6d: Quantization & Export

Converts a float32 HalfKPNet checkpoint (weights_v0_f32.pt) into the MNUE
binary format that C++ nnue_load() reads.

Quantization scheme
-------------------
The float model clamps activations to [0, 1]; the C++ uses [0, 127].
All integer arrays are derived from the float weights using fixed scales:

  QFT = 127        float accumulator [0,1] -> int16 [0,127]
  QL2 = 64         L2 weight scale  (consistent with NNUE_L2_SHIFT = 6)
  QL3 = SCALE/QFT  L3 weight scale  (400/127, makes /SCALE give centipawns)

  ft_weights  int16  [FT_IN, L1] = round(float_weight * QFT)
  ft_biases   int16  [L1]        = round(float_bias   * QFT)
  l2_weights  int8   [2*L1, L2]  = round(float_l2.T  * QL2)
  l2_biases   int32  [L2]        = round(float_bias   * QFT * QL2)
  l3_weights  int8   [L2]        = round(float_weight * QL3)
  l3_bias     int32  scalar      = round(float_bias   * SCALE)

Derivation sketch:
  acc_int16   = QFT * acc_float   =>  l1_int8 in [0,127]
  L2 dot + bias >> 6 in [0,127]   =>  QL2 = 64, l2_bias scaled by QFT*QL2
  L3 dot / SCALE = out_cp         =>  QL3 = SCALE/QFT, l3_bias scaled by SCALE

Perspective convention
----------------------
The training model always uses [white | black] input order and outputs a
White-perspective centipawn score.  The C++ nnue_forward must match this:
  - always build L1 as [white_acc | black_acc]
  - return (stm == WHITE) ? raw : -raw   to give stm-perspective output

This script prints a reminder if nnue.cpp has not been patched.

Usage
-----
    python quantize.py --checkpoint runs/v0/weights_v0_f32.pt \\
                       --output weights_v0.bin
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / 'core'))
from model import HalfKPNet, NNUE_FT_IN, NNUE_L1, NNUE_L2, NNUE_SCALE

# Binary format constants — must match nnue.cpp
NNUE_MAGIC    = 0x4D4E5545   # "MNUE"
NNUE_VERSION  = 1
NNUE_L2_SHIFT = 6

# Quantization scale factors (see derivation in module docstring)
QFT = 127
QL2 = 64
QL3 = float(NNUE_SCALE) / float(QFT)   # 400 / 127 ≈ 3.1496

EXPECTED_FILE_SIZE = (
    16                           # header
    + NNUE_FT_IN * NNUE_L1 * 2  # ft_weights    int16
    + NNUE_L1 * 2                # ft_biases     int16
    + 2 * NNUE_L1 * NNUE_L2     # l2_weights    int8
    + NNUE_L2 * 4                # l2_biases     int32
    + NNUE_L2                    # l3_weights    int8
    + 4                          # l3_bias       int32
)


def _arch_hash() -> int:
    """FNV-1a 64-bit over architecture constants; must match compute_arch_hash() in nnue.cpp."""
    MASK      = (1 << 64) - 1
    FNV_PRIME = 1099511628211
    h         = 14695981039346656037   # FNV offset basis
    for v in [NNUE_FT_IN, NNUE_L1, NNUE_L2, NNUE_L2_SHIFT, int(NNUE_SCALE)]:
        for i in range(8):
            h = ((h ^ ((v >> (i * 8)) & 0xFF)) * FNV_PRIME) & MASK
    return h


def _q16(arr: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(np.round(arr * scale), -32768, 32767).astype(np.int16)


def _q8(arr: np.ndarray, scale: float) -> tuple[np.ndarray, int]:
    rounded = np.round(arr * scale)
    n_clipped = int(np.sum(np.abs(rounded) > 127))
    return np.clip(rounded, -127, 127).astype(np.int8), n_clipped


def _q32(arr: np.ndarray, scale: float) -> np.ndarray:
    return np.round(arr * scale).astype(np.int32)


def _load_model(checkpoint: Path) -> HalfKPNet:
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    # Handle both plain state_dicts and the wrapped dict from save_checkpoint()
    state_dict = raw.get("model", raw) if isinstance(raw, dict) and "model" in raw else raw
    model = HalfKPNet()
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _print_range(label: str, arr: np.ndarray) -> None:
    print(f"  {label:<16}  float range [{arr.min():+.4f}, {arr.max():+.4f}]")


def export(checkpoint: Path, output: Path) -> None:
    print(f"Loading: {checkpoint}")
    model = _load_model(checkpoint)

    ft_w = model.ft_weight().detach().float().numpy()   # [FT_IN, L1]
    ft_b = model.ft_bias.detach().float().numpy()        # [L1]
    l2_w = model.l2.weight.detach().float().numpy()      # [L2, 2*L1]
    l2_b = model.l2.bias.detach().float().numpy()        # [L2]
    l3_w = model.l3.weight[0].detach().float().numpy()   # [L2]
    l3_b = model.l3.bias[0].detach().float().item()      # scalar

    print("\nFloat weight statistics:")
    _print_range("ft_weights", ft_w)
    _print_range("ft_biases",  ft_b)
    _print_range("l2_weights", l2_w)
    _print_range("l2_biases",  l2_b)
    _print_range("l3_weights", l3_w)
    print(f"  {'l3_bias':<16}  {l3_b:+.4f}")

    # Quantize
    #   Note: PyTorch Linear stores weights as [out, in]; C++ expects [in, out].
    #   l2_w.T transposes [L2, 2*L1] -> [2*L1, L2].
    ft_weights_q = _q16(ft_w,    QFT)
    ft_biases_q  = _q16(ft_b,    QFT)
    l2_weights_q, n_l2_clip = _q8(l2_w.T, QL2)
    l2_biases_q  = _q32(l2_b, float(QFT) * float(QL2))
    l3_weights_q, n_l3_clip = _q8(l3_w,   QL3)
    l3_bias_q    = int(round(l3_b * NNUE_SCALE))

    print("\nQuantization results:")
    print(f"  ft_weights_int16  range [{ft_weights_q.min()}, {ft_weights_q.max()}]")
    print(f"  ft_biases_int16   range [{ft_biases_q.min()},  {ft_biases_q.max()}]")
    print(f"  l2_weights_int8   range [{l2_weights_q.min()}, {l2_weights_q.max()}]"
          + (f"  ({n_l2_clip} clipped)" if n_l2_clip else ""))
    print(f"  l2_biases_int32   range [{l2_biases_q.min()}, {l2_biases_q.max()}]")
    print(f"  l3_weights_int8   range [{l3_weights_q.min()}, {l3_weights_q.max()}]"
          + (f"  ({n_l3_clip} clipped)" if n_l3_clip else ""))
    print(f"  l3_bias_int32     {l3_bias_q}")

    if n_l2_clip > 0:
        print(f"\n  WARNING: {n_l2_clip}/{l2_w.size} L2 weights clipped — quantization error may be elevated.")
    if n_l3_clip > 0:
        print(f"\n  WARNING: {n_l3_clip}/{l3_w.size} L3 weights clipped.")

    # Shape assertions
    assert ft_weights_q.shape == (NNUE_FT_IN, NNUE_L1)
    assert ft_biases_q.shape  == (NNUE_L1,)
    assert l2_weights_q.shape == (2 * NNUE_L1, NNUE_L2)
    assert l2_biases_q.shape  == (NNUE_L2,)
    assert l3_weights_q.shape == (NNUE_L2,)

    arch = _arch_hash()
    print(f"\nWriting {output}  (arch_hash = 0x{arch:016X})")

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as f:
        f.write(struct.pack("<IIQ", NNUE_MAGIC, NNUE_VERSION, arch))
        # All arrays written in C-contiguous, little-endian row-major order
        f.write(ft_weights_q.astype("<i2").tobytes())   # int16 LE
        f.write(ft_biases_q.astype("<i2").tobytes())    # int16 LE
        f.write(l2_weights_q.astype("i1").tobytes())    # int8  (byte order irrelevant)
        f.write(l2_biases_q.astype("<i4").tobytes())    # int32 LE
        f.write(l3_weights_q.astype("i1").tobytes())    # int8
        f.write(struct.pack("<i", l3_bias_q))           # int32 LE scalar

    actual_size = output.stat().st_size
    if actual_size != EXPECTED_FILE_SIZE:
        sys.exit(f"ERROR: file size {actual_size} != expected {EXPECTED_FILE_SIZE}")
    print(f"OK — {actual_size / 1e6:.1f} MB written, size verified.")

    print("""
Perspective reminder:
  The model was trained with [white | black] input order (White-perspective output).
  Ensure nnue.cpp nnue_forward() uses [white | black] order and negates for Black:
      const int16_t* first  = acc.white;
      const int16_t* second = acc.black;
      return (stm == WHITE) ? score : -score;
""")


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize HalfKPNet float32 -> MNUE .bin")
    ap.add_argument("--checkpoint", required=True, type=Path,
                    help="Path to weights_v0_f32.pt produced by train.py")
    ap.add_argument("--output", required=True, type=Path,
                    help="Output path for weights_v0.bin")
    args = ap.parse_args()

    if not args.checkpoint.exists():
        sys.exit(f"Checkpoint not found: {args.checkpoint}")

    export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
