#!/usr/bin/env python3
"""
training/rescore.py — Phase 6e: Stockfish Rescoring of Self-Play PGN

Reads a self-play PGN (from selfplay.sh), re-evaluates every sampled position
using Stockfish, and writes a MDTA binary dataset (same format as extract.py).
The output can be merged with Lichess data for the next bootstrap round.

Key differences from extract.py:
  - No Elo filter (self-play games have no player ratings)
  - Stockfish rescoring is mandatory (self-play evals are at shallow depth)
  - Up to --samples-per-game positions are sampled per game (configurable;
    default 4 since self-play games are more decorrelated than Lichess games)
  - Accepts --round N to embed the bootstrap round in the log output

Binary output format (.bin) — identical to extract.py output:
  Header (16 bytes):
    [0..3]   magic  b"MDTA"
    [4..7]   version uint32 LE = 1
    [8..15]  record_count uint64 LE

  Per record (variable length):
    [var]  FEN bytes (ASCII), newline-terminated
    [2]    score int16 LE — centipawns, White-perspective
    [2]    result float16 LE — 1.0=white win, 0.5=draw, 0.0=black win

Usage:
    python rescore.py --input selfplay_r1.pgn --output selfplay_r1.bin \\
                      --stockfish /usr/local/bin/stockfish
    python rescore.py --input selfplay_r1.pgn --output selfplay_r1.bin \\
                      --stockfish /usr/local/bin/stockfish \\
                      --samples-per-game 4 --min-ply 8 --max-eval 1000 \\
                      --round 1 --workers 1
    python rescore.py --help
"""
from __future__ import annotations

import argparse
import io
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

MAGIC          = b"MDTA"
VERSION        = 1
HEADER_FORMAT  = "<4sIQ"
HEADER_SIZE    = 16
SCORE_MAX      = 32767

RESULT_MAP: dict[str, float] = {
    "1-0":     1.0,
    "0-1":     0.0,
    "1/2-1/2": 0.5,
}


def _patch_header(f: io.RawIOBase, count: int) -> None:
    pos = f.tell()
    f.seek(0)
    f.write(struct.pack(HEADER_FORMAT, MAGIC, VERSION, count))
    f.seek(pos)


def _stockfish_eval_white(engine: chess.engine.SimpleEngine, board: chess.Board) -> int | None:
    """Return Stockfish's centipawn eval from White's perspective, or None on error."""
    try:
        info = engine.analyse(board, chess.engine.Limit(depth=20))
        score = info["score"].white()
        if score.is_mate():
            return None
        cp = score.score()
        return cp
    except Exception:
        return None


def _sample_positions(
    game: chess.pgn.Game,
    min_ply: int,
    max_ply: int,
    max_eval_cp: int,
    n_samples: int,
) -> list[tuple[chess.Board, str]]:
    """
    Walk the main line of a game and collect candidate positions.
    A candidate must:
      - be at ply >= min_ply
      - not be the final position (might be checkmate/stalemate)
      - have |embedded_eval| <= max_eval_cp  (skips blown positions)

    Returns a random sample of up to n_samples (board, fen) pairs.
    """
    candidates: list[tuple[chess.Board, str]] = []
    board = game.board()
    ply = 0

    for node in game.mainline():
        board.push(node.move)
        ply += 1
        if ply < min_ply:
            continue
        if board.is_game_over():
            continue
        # Respect embedded eval gate if present — skip near-decided positions
        comment = node.comment or ""
        eval_ok = True
        if "%eval" in comment:
            try:
                ev_str = comment.split("%eval")[1].split("]")[0].lstrip()
                ev = float(ev_str.replace("#", "1000"))
                if abs(ev) * 100 > max_eval_cp:
                    eval_ok = False
            except (ValueError, IndexError):
                pass
        if not eval_ok:
            continue
        candidates.append((board.copy(), board.fen()))

    if not candidates:
        return []

    k = min(n_samples, len(candidates))
    return random.sample(candidates, k)


def rescore(
    input_pgn:      Path,
    output_bin:     Path,
    stockfish_path: str,
    min_ply:        int,
    max_eval:       int,
    samples:        int,
    progress_every: int,
    round_num:      int,
) -> None:
    print(f"[Round {round_num}] Rescoring: {input_pgn}  →  {output_bin}")
    print(f"  stockfish:     {stockfish_path}")
    print(f"  min_ply:       {min_ply}")
    print(f"  max_eval:      {max_eval} cp")
    print(f"  samples/game:  {samples}")

    try:
        sf_engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        # Use 4 threads if available; Stockfish depth=20 is fast enough
        if "Threads" in sf_engine.options:
            sf_engine.configure({"Threads": 4, "Hash": 256})
    except FileNotFoundError:
        sys.exit(f"ERROR: Stockfish not found at '{stockfish_path}'")

    output_bin.parent.mkdir(parents=True, exist_ok=True)

    games_seen    = 0
    records_written = 0
    position_skip = 0
    start_time    = time.time()

    with open(output_bin, "wb") as f:
        # Write placeholder header; patched at end with final count
        f.write(struct.pack(HEADER_FORMAT, MAGIC, VERSION, 0))

        try:
            with open(input_pgn, encoding="utf-8", errors="replace") as pgn_file:
                while True:
                    game = chess.pgn.read_game(pgn_file)
                    if game is None:
                        break

                    games_seen += 1

                    result_str = game.headers.get("Result", "*")
                    if result_str not in RESULT_MAP:
                        continue
                    white_result = RESULT_MAP[result_str]

                    positions = _sample_positions(
                        game, min_ply, 500, max_eval, samples
                    )

                    for board, fen in positions:
                        cp = _stockfish_eval_white(sf_engine, board)
                        if cp is None:
                            position_skip += 1
                            continue
                        if abs(cp) > max_eval:
                            position_skip += 1
                            continue

                        score_i16 = max(-SCORE_MAX, min(SCORE_MAX, cp))
                        result_f16 = np.float16(white_result)

                        fen_bytes = fen.encode("ascii") + b"\n"
                        f.write(fen_bytes)
                        f.write(struct.pack("<h", score_i16))
                        f.write(result_f16.tobytes())

                        records_written += 1

                    if games_seen % progress_every == 0:
                        elapsed = time.time() - start_time
                        rate = games_seen / elapsed if elapsed > 0 else 0
                        print(
                            f"  games={games_seen:,}  records={records_written:,}"
                            f"  skipped={position_skip:,}  rate={rate:.0f} g/s"
                        )

        except KeyboardInterrupt:
            print("\nInterrupted — finalising partial output.")
        finally:
            sf_engine.quit()
            _patch_header(f, records_written)  # type: ignore[arg-type]

    elapsed = time.time() - start_time
    print(
        f"\nDone.  games={games_seen:,}  records={records_written:,}"
        f"  skipped={position_skip:,}  elapsed={elapsed/3600:.2f}h"
    )
    size_mb = output_bin.stat().st_size / 1e6
    print(f"Written: {output_bin}  ({size_mb:.1f} MB)")
    print(
        f"\nNext step:\n"
        f"  python features.py --input {output_bin} "
        f"--output selfplay_r{round_num}_features.bin --workers 8\n"
        f"  # Then merge with Lichess features and re-run train.py --resume best.pt"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Rescore self-play PGN with Stockfish → MDTA binary"
    )
    ap.add_argument("--input",     required=True, type=Path, help="Self-play PGN from selfplay.sh")
    ap.add_argument("--output",    required=True, type=Path, help="Output .bin in MDTA format")
    ap.add_argument("--stockfish", required=True, help="Path to Stockfish executable")
    ap.add_argument("--samples-per-game", dest="samples", type=int, default=4,
                    help="Positions sampled per game (default: 4)")
    ap.add_argument("--min-ply",   type=int, default=8,
                    help="Skip first N plies of each game (default: 8)")
    ap.add_argument("--max-eval",  type=int, default=1000,
                    help="Skip positions with |eval| > N cp (default: 1000)")
    ap.add_argument("--progress-every", type=int, default=1000,
                    help="Log progress every N games (default: 1000)")
    ap.add_argument("--round",     type=int, default=1,
                    help="Bootstrap round number for logging (default: 1)")
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"Input PGN not found: {args.input}")

    rescore(
        input_pgn=args.input,
        output_bin=args.output,
        stockfish_path=args.stockfish,
        min_ply=args.min_ply,
        max_eval=args.max_eval,
        samples=args.samples,
        progress_every=args.progress_every,
        round_num=args.round,
    )


if __name__ == "__main__":
    main()
