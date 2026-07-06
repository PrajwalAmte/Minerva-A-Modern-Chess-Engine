#!/usr/bin/env python3
"""
training/features.py — Phase 6b: Feature Extraction

Read a dataset .bin produced by extract.py and compute HalfKP feature indices
for each position. Write a fixed-width feature .bin suitable for fast
memory-mapped loading during training (see dataset.py).

The HalfKP encoding exactly mirrors nnue/features.h:
  index = king_sq * 640 + (piece_type * 2 + is_opponent) * 64 + piece_sq

  piece_type : PAWN=0, KNIGHT=1, BISHOP=2, ROOK=3, QUEEN=4  (KING excluded)
  is_opponent: 1 if piece_color != perspective, else 0
  king_sq    : square of the perspective side's king [0, 63]  A1=0, H8=63
  piece_sq   : square of the non-king piece [0, 63]

Each position activates at most 30 features per perspective (max non-king
pieces on a full board). Records are padded to 32 slots with sentinel 0xFFFF.

Feature binary format (.bin):
  Header (16 bytes):
    [0..3]   magic  b"MFTS"
    [4..7]   version uint32 LE = 1
    [8..15]  record_count uint64 LE

  Per record (136 bytes, fixed-width for random-access memmap):
    white_features  uint16[32]  — active HalfKP indices; 0xFFFF = empty slot
    black_features  uint16[32]  — active HalfKP indices; 0xFFFF = empty slot
    score           float32     — centipawns, White-perspective
    result          float32     — 1.0=white win, 0.5=draw, 0.0=black win

Usage:
    python features.py --input data/lichess_2200.bin --output data/features_2200.bin
    python features.py --input data/lichess_2200.bin --output data/features_2200.bin --workers 8
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import chess
import numpy as np

# Constants — must match nnue/features.h and nnue/nnue.h

HALFKP_FEATURES   = 40960   # NNUE_FT_IN
FEATURES_PER_SIDE = 32      # slots per perspective in the feature record
SENTINEL          = 0xFFFF  # padding value for unused slots

DATASET_MAGIC  = b"MDTA"
DATASET_HEADER = "<4sIQ"
DATASET_HDR_SZ = 16

FEATURE_MAGIC   = b"MFTS"
FEATURE_VERSION = 1
FEATURE_HEADER  = "<4sIQ"
FEATURE_HDR_SZ  = 16

# Structured numpy dtype for one 136-byte feature record.
# white_features + black_features: 32×uint16 each = 64+64 = 128 bytes
# score + result: float32 each = 4+4 = 8 bytes  →  total 136 bytes
RECORD_DTYPE = np.dtype([
    ("white_features", np.uint16, (FEATURES_PER_SIDE,)),
    ("black_features", np.uint16, (FEATURES_PER_SIDE,)),
    ("score",          np.float32),
    ("result",         np.float32),
])
assert RECORD_DTYPE.itemsize == 136, f"RECORD_DTYPE size mismatch: {RECORD_DTYPE.itemsize}"

# Map python-chess piece type constants → C++ HalfKP piece_type indices.
# python-chess: PAWN=1, KNIGHT=2, BISHOP=3, ROOK=4, QUEEN=5
# C++ enum:     PAWN=0, KNIGHT=1, BISHOP=2, ROOK=3, QUEEN=4
_PT_MAP: dict[int, int] = {
    chess.PAWN:   0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK:   3,
    chess.QUEEN:  4,
}

# Color conventions: python-chess WHITE=True(1), BLACK=False(0)
# C++:              WHITE=0, BLACK=1  →  cpp_color = 0 if pc_color==chess.WHITE else 1
WHITE_CPP = 0
BLACK_CPP = 1


# HalfKP index computation — mirrors halfkp_index() in nnue/features.h

def halfkp_index(
    perspective: int,
    ksq: int,
    piece_sq: int,
    piece_type: int,
    piece_color: int,
) -> int:
    """Return the HalfKP feature index for one piece from one perspective.

    All arguments use C++ conventions:
      perspective / piece_color: WHITE_CPP=0, BLACK_CPP=1
      ksq / piece_sq: A1=0 .. H8=63  (matches python-chess square encoding)
      piece_type: PAWN=0 .. QUEEN=4  (KING excluded)

    Must produce identical results to halfkp_index() in nnue/features.h.
    """
    is_opp = 1 if piece_color != perspective else 0
    return ksq * 640 + (piece_type * 2 + is_opp) * 64 + piece_sq


def compute_halfkp(board: chess.Board) -> tuple[list[int], list[int]]:
    """Return (white_features, black_features) as lists of HalfKP indices.

    Mirrors for_each_halfkp_feature() in nnue/features.h.  Iterates all
    non-king pieces and computes one index per piece per perspective.
    """
    white_ksq = board.king(chess.WHITE)
    black_ksq = board.king(chess.BLACK)
    white_features: list[int] = []
    black_features: list[int] = []

    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is None or piece.piece_type == chess.KING:
            continue

        pt = _PT_MAP[piece.piece_type]
        pc = WHITE_CPP if piece.color == chess.WHITE else BLACK_CPP

        white_features.append(halfkp_index(WHITE_CPP, white_ksq, sq, pt, pc))
        black_features.append(halfkp_index(BLACK_CPP, black_ksq, sq, pt, pc))

    return white_features, black_features


def pad_features(features: list[int]) -> list[int]:
    """Truncate to FEATURES_PER_SIDE and fill remaining slots with SENTINEL."""
    out = features[:FEATURES_PER_SIDE]
    out += [SENTINEL] * (FEATURES_PER_SIDE - len(out))
    return out


# Per-record processing (top-level so ProcessPoolExecutor can pickle it)

def _process_record(record: tuple[str, int, float]) -> bytes | None:
    """Compute the 136-byte binary feature record for (fen, score_cp, result).

    Returns None if the FEN is invalid or an index falls outside [0, HALFKP_FEATURES).
    """
    fen, score_cp, result = record

    try:
        board = chess.Board(fen)
    except Exception:
        return None

    wf, bf = compute_halfkp(board)

    # Validate all indices before writing.
    for idx in wf + bf:
        if not (0 <= idx < HALFKP_FEATURES):
            return None

    wf_arr = np.array(pad_features(wf), dtype=np.uint16)
    bf_arr = np.array(pad_features(bf), dtype=np.uint16)

    return (
        wf_arr.tobytes()
        + bf_arr.tobytes()
        + struct.pack("<f", float(score_cp))
        + struct.pack("<f", float(result))
    )


def _process_batch(batch: list[tuple[str, int, float]]) -> tuple[list[bytes], int]:
    """Process a list of records; used as the unit of work for worker processes."""
    packed_list: list[bytes] = []
    n_errors = 0
    for record in batch:
        packed = _process_record(record)
        if packed is None:
            n_errors += 1
        else:
            packed_list.append(packed)
    return packed_list, n_errors


# Dataset streaming reader

def iter_dataset(path: Path):
    """Yield (fen, score_cp, result) tuples by streaming a dataset .bin file."""
    with open(path, "rb") as f:
        raw_header = f.read(DATASET_HDR_SZ)
        if len(raw_header) < DATASET_HDR_SZ:
            sys.exit(f"Dataset file too short: {path}")

        magic, version, count = struct.unpack(DATASET_HEADER, raw_header)
        if magic != DATASET_MAGIC:
            sys.exit(f"Bad dataset magic: {magic!r} (expected {DATASET_MAGIC!r})")
        if version != 1:
            sys.exit(f"Unsupported dataset version: {version}")

        print(f"Dataset: {count:,} records in {path.name}", file=sys.stderr)

        for i in range(count):
            fen_bytes = bytearray()
            while True:
                ch = f.read(1)
                if not ch or ch == b"\n":
                    break
                fen_bytes += ch

            fixed = f.read(4)
            if len(fixed) < 4:
                print(
                    f"Warning: truncated record at index {i}; stopping early.",
                    file=sys.stderr,
                )
                return

            score_cp = struct.unpack("<h", fixed[:2])[0]
            result   = struct.unpack("<e", fixed[2:])[0]

            yield fen_bytes.decode("ascii", errors="replace"), score_cp, float(result)


# Entry point

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 6b: compute HalfKP feature indices from a dataset .bin"
    )
    parser.add_argument(
        "--input", required=True,
        help="Dataset .bin file from extract.py",
    )
    parser.add_argument(
        "--output", required=True,
        help="Output feature .bin path",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of parallel worker processes (default: 1; set >1 for large datasets)",
    )
    parser.add_argument(
        "--chunk", type=int, default=4096,
        help="Records per work chunk when --workers > 1 (default: 4096)",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    record_count = 0
    errors = 0

    with open(out_path, "wb") as out:
        out.write(b"\x00" * FEATURE_HDR_SZ)  # placeholder; patched after all records

        records_iter = iter_dataset(Path(args.input))

        if args.workers > 1:
            record_count, errors = _run_parallel(
                records_iter, out, args.workers, args.chunk
            )
        else:
            for item in records_iter:
                packed = _process_record(item)
                if packed is None:
                    errors += 1
                    continue
                out.write(packed)
                record_count += 1
                if record_count % 100_000 == 0:
                    print(
                        f"  written {record_count:,} records  errors={errors}",
                        file=sys.stderr,
                    )

        # Patch the header with the final record count.
        out.seek(0)
        out.write(struct.pack(FEATURE_HEADER, FEATURE_MAGIC, FEATURE_VERSION, record_count))

    print(
        f"Done.  records={record_count:,}  errors={errors}  -> {out_path}",
        file=sys.stderr,
    )


def _run_parallel(
    records_iter,
    out,
    n_workers: int,
    chunk_size: int,
) -> tuple[int, int]:
    """Process records in parallel using ProcessPoolExecutor.

    Maintains output ordering by draining futures in FIFO order once the
    in-flight queue reaches 2× the worker count.
    """
    from concurrent.futures import ProcessPoolExecutor
    from collections import deque

    record_count = 0
    errors = 0
    chunk: list = []
    futures: deque = deque()

    def drain_oldest() -> None:
        nonlocal record_count, errors
        f = futures.popleft()
        packed_list, n_errors = f.result()
        for packed in packed_list:
            out.write(packed)
            record_count += 1
        errors += n_errors
        if record_count % 100_000 == 0:
            print(
                f"  written {record_count:,} records  errors={errors}",
                file=sys.stderr,
            )

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for item in records_iter:
            chunk.append(item)
            if len(chunk) >= chunk_size:
                futures.append(executor.submit(_process_batch, chunk))
                chunk = []
                # Keep at most 2× workers futures in flight for backpressure.
                while len(futures) >= n_workers * 2:
                    drain_oldest()

        if chunk:
            futures.append(executor.submit(_process_batch, chunk))

        while futures:
            drain_oldest()

    return record_count, errors


if __name__ == "__main__":
    main()
