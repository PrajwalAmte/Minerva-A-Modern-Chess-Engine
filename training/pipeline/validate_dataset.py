#!/usr/bin/env python3
"""
training/validate_dataset.py — Phase 6a: Dataset Validation

Sanity-check a dataset .bin file produced by extract.py.

Checks performed:
  1. Magic and version match expected values
  2. Actual record count on disk matches the header field
  3. Score distribution: mean, std, 10th/50th/90th percentiles
  4. Result balance: white win / draw / black win proportions
  5. FEN validity (spot-checked via python-chess every 1000 records)
  6. Duplicate FEN detection in the first --dup-window records

Usage:
    python validate_dataset.py --input data/lichess_2200.bin
    python validate_dataset.py --input data/lichess_2200.bin --quick 100000
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import chess

MAGIC = b"MDTA"
HEADER_FORMAT = "<4sIQ"
HEADER_SIZE = 16

FEN_SPOT_CHECK_INTERVAL = 1000



# Binary reading


def read_header(f) -> tuple[bytes, int, int]:
    raw = f.read(HEADER_SIZE)
    if len(raw) < HEADER_SIZE:
        sys.exit("File too short to contain a valid header.")
    magic, version, count = struct.unpack(HEADER_FORMAT, raw)
    return magic, version, count


def iter_records(f, limit: int = 0):
    """Yield (fen, score_cp, result) tuples from the current file position."""
    yielded = 0
    while True:
        fen_bytes = bytearray()
        while True:
            ch = f.read(1)
            if not ch:
                return
            if ch == b"\n":
                break
            fen_bytes += ch

        fixed = f.read(4)
        if len(fixed) < 4:
            return

        score_cp = struct.unpack("<h", fixed[:2])[0]
        result   = struct.unpack("<e", fixed[2:])[0]

        yield fen_bytes.decode("ascii", errors="replace"), score_cp, float(result)

        yielded += 1
        if limit and yielded >= limit:
            return



# Statistics helpers


def _percentile(sorted_data: list[float], p: float) -> float:
    if not sorted_data:
        return float("nan")
    k = (len(sorted_data) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(sorted_data) - 1)
    return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (k - lo)



# Entry point


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 6a: validate a dataset .bin file from extract.py"
    )
    parser.add_argument(
        "--input", required=True,
        help="Dataset .bin file to validate",
    )
    parser.add_argument(
        "--quick", type=int, default=0,
        help="Stop after the first N records instead of scanning the whole file (0 = full scan)",
    )
    parser.add_argument(
        "--dup-window", type=int, default=10_000,
        help="Check for duplicate FENs within the first N records (default: 10000)",
    )
    args = parser.parse_args()

    path = Path(args.input)
    if not path.exists():
        sys.exit(f"File not found: {path}")

    scores: list[int] = []
    results: list[float] = []
    invalid_fens = 0
    actual_count = 0
    fen_window: dict[str, int] = {}
    duplicates = 0

    with open(path, "rb") as f:
        magic, version, header_count = read_header(f)

        # Header checks.
        magic_ok   = magic == MAGIC
        version_ok = version == 1
        print(f"Magic:           {magic!r}  ({'OK' if magic_ok else 'MISMATCH — expected ' + repr(MAGIC)})")
        print(f"Version:         {version}  ({'OK' if version_ok else 'UNEXPECTED'})")
        print(f"Header count:    {header_count:,}")
        print()

        if not magic_ok:
            sys.exit("Aborting: magic mismatch.")

        limit = args.quick or 0
        for fen, score_cp, result in iter_records(f, limit=limit):
            scores.append(score_cp)
            results.append(result)
            actual_count += 1

            if actual_count % 1_000_000 == 0:
                print(f"  scanned {actual_count:,} records...", file=sys.stderr)

            # FEN spot-check.
            if actual_count % FEN_SPOT_CHECK_INTERVAL == 1:
                try:
                    chess.Board(fen)
                except Exception:
                    invalid_fens += 1

            # Duplicate check in the first dup_window records.
            if actual_count <= args.dup_window:
                if fen in fen_window:
                    duplicates += 1
                else:
                    fen_window[fen] = actual_count

    # Record count check.
    print(f"Records scanned: {actual_count:,}")
    if not args.quick:
        count_ok = actual_count == header_count
        print(
            f"Count match:     {'OK' if count_ok else 'MISMATCH — header=' + str(header_count)}"
        )
    else:
        count_ok = True  # partial scan; count check not meaningful
        print(f"(Partial scan of {args.quick:,} records — full count check skipped)")

    print()

    # Score distribution.
    if scores:
        n = len(scores)
        mean = sum(float(s) for s in scores) / n
        std  = (sum((float(s) - mean) ** 2 for s in scores) / n) ** 0.5
        sorted_scores = sorted(float(s) for s in scores)
        p10 = _percentile(sorted_scores, 0.10)
        p50 = _percentile(sorted_scores, 0.50)
        p90 = _percentile(sorted_scores, 0.90)

        print("Score distribution (White-perspective centipawns):")
        print(f"  mean = {mean:+.1f} cp   std = {std:.1f} cp")
        print(f"  p10  = {p10:+.0f} cp   p50 = {p50:+.0f} cp   p90 = {p90:+.0f} cp")
        print()

    # Result balance.
    if results:
        n = len(results)
        white_wins = sum(1 for r in results if r > 0.75) / n
        draws      = sum(1 for r in results if 0.25 <= r <= 0.75) / n
        black_wins = sum(1 for r in results if r < 0.25) / n

        print("Result balance:")
        print(f"  White wins: {white_wins:.1%}   Draws: {draws:.1%}   Black wins: {black_wins:.1%}")
        print()

    # FEN and duplicate summary.
    checked_fens = max(1, actual_count // FEN_SPOT_CHECK_INTERVAL)
    print(f"Invalid FENs (1 in {FEN_SPOT_CHECK_INTERVAL} spot-checked): {invalid_fens} / {checked_fens}")
    print(f"Duplicate FENs in first {min(actual_count, args.dup_window):,} records: {duplicates}")
    print()

    # Final verdict.
    issues: list[str] = []
    if not magic_ok:
        issues.append("magic mismatch")
    if not version_ok:
        issues.append(f"unexpected version {version}")
    if not count_ok:
        issues.append(f"record count mismatch (header={header_count:,}, actual={actual_count:,})")
    if invalid_fens > 0:
        issues.append(f"{invalid_fens} invalid FEN(s) detected in spot check")
    if duplicates > 0:
        issues.append(f"{duplicates} duplicate FEN(s) in first {args.dup_window:,} records")

    if issues:
        print(f"FAIL: {', '.join(issues)}")
        sys.exit(1)
    else:
        print("OK: all checks passed.")


if __name__ == "__main__":
    main()
