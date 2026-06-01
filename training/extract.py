#!/usr/bin/env python3
"""
training/extract.py — Phase 6a: Data Collection

Parse Lichess PGN files (plain .pgn or .pgn.zst compressed), filter game
positions by player Elo and position quality, and write a binary dataset file
ready for Phase 6b feature extraction.

Binary dataset format (.bin):
  Header (16 bytes):
    [0..3]   magic  b"MDTA"
    [4..7]   version uint32 LE = 1
    [8..15]  record_count uint64 LE

  Per record (variable length):
    [var]  FEN bytes (ASCII), newline-terminated
    [2]    score int16 LE — centipawns, White-perspective (positive = white winning)
    [2]    result float16 LE — 1.0=white win, 0.5=draw, 0.0=black win

Filtering rules applied per game:
  - Both players must have Elo >= --min-elo (default 2200)
  - Game result must be decisive or draw (not abandoned / "*")
  - Skip first --min-ply half-moves (default 8) — avoids pure opening theory
  - Skip positions with |eval| > --max-eval cp (default 1000) — avoids decided games
  - One position randomly sampled per game — reduces inter-game correlation

Eval source:
  Default: uses embedded Lichess %eval annotations (fast; no external tools).
           Games without annotations are skipped.
  --stockfish PATH: launches Stockfish as a subprocess and re-evaluates the
           sampled position. Useful for games without annotations or when
           higher-accuracy evals are needed.

Usage:
    python extract.py --input games.pgn.zst --output data/lichess_2200.bin
    python extract.py --input /data/lichess/ --output data/lichess_2200.bin
    python extract.py --input games.pgn --output out.bin --stockfish /usr/bin/stockfish
    python extract.py --help
"""
from __future__ import annotations

import argparse
import io
import random
import struct
import sys
from pathlib import Path

import chess
import chess.pgn

MAGIC = b"MDTA"
VERSION = 1
HEADER_FORMAT = "<4sIQ"  # magic(4) version(4) count(8)
HEADER_SIZE = 16

SCORE_MAX = 32767  # int16 ceiling; stays within centipawn range

# Maps PGN result strings to float training targets.
RESULT_MAP: dict[str, float] = {
    "1-0":     1.0,
    "0-1":     0.0,
    "1/2-1/2": 0.5,
}



# Input helpers

def open_pgn_source(path: Path) -> io.TextIOWrapper:
    """Return a text-mode readable for a .pgn or .pgn.zst/.pgn.gz file."""
    if path.suffix == ".zst":
        try:
            import zstandard as zstd
        except ImportError:
            sys.exit(
                "The 'zstandard' package is required for .zst files.\n"
                "Install it with: pip install zstandard"
            )
        cctx = zstd.ZstdDecompressor()
        raw = open(path, "rb")
        stream = cctx.stream_reader(raw)
        return io.TextIOWrapper(stream, encoding="utf-8", errors="replace")

    if path.suffix == ".gz":
        import gzip
        return io.TextIOWrapper(
            gzip.open(path, "rb"), encoding="utf-8", errors="replace"
        )

    return open(path, encoding="utf-8", errors="replace")


def iter_pgn_files(source: Path):
    """Yield Path objects for all PGN files under source (file or directory)."""
    if source.is_file():
        yield source
        return
    for ext in ("*.pgn", "*.pgn.zst", "*.pgn.gz"):
        yield from sorted(source.glob(ext))



# Eval extraction


def eval_from_node(node: chess.pgn.GameNode) -> int | None:
    """Extract centipawn eval from a game node's %eval annotation.

    Returns the score in centipawns from White's perspective, or None if the
    annotation is absent or represents an unparseable value.
    Mate scores are mapped to ±10000 and will be filtered by |score|>max_eval.
    """
    pov = node.eval()
    if pov is None:
        return None
    score = pov.white().score(mate_score=10000)
    if score is None:
        return None
    return max(-SCORE_MAX, min(SCORE_MAX, score))



# Per-game position collection


def collect_candidates(
    game: chess.pgn.Game,
    min_ply: int,
    max_abs_eval: int,
) -> list[tuple[str, int]]:
    """Walk the main line and return (fen, eval_cp) pairs for valid positions.

    A position is valid when:
      - It occurs at or after half-move `min_ply`
      - Its embedded %eval is present and |eval| <= max_abs_eval
    """
    candidates: list[tuple[str, int]] = []
    node: chess.pgn.GameNode = game

    while not node.is_end():
        node = node.next()  # type: ignore[assignment]
        board = node.board()

        if board.ply() < min_ply:
            continue

        score = eval_from_node(node)
        if score is None:
            continue
        if abs(score) > max_abs_eval:
            continue

        candidates.append((board.fen(), score))

    return candidates


def collect_and_rescore_with_stockfish(
    game: chess.pgn.Game,
    engine,
    depth: int,
    min_ply: int,
    max_abs_eval: int,
    rng: random.Random,
) -> tuple[str, int] | None:
    """Select one position from the game and evaluate it with Stockfish.

    Falls back to up to 3 random draws before giving up.
    """
    boards: list[str] = []
    node: chess.pgn.GameNode = game

    while not node.is_end():
        node = node.next()  # type: ignore[assignment]
        if node.board().ply() >= min_ply:
            boards.append(node.board().fen())

    if not boards:
        return None

    for _ in range(3):
        fen = rng.choice(boards)
        board = chess.Board(fen)
        info = engine.analyse(board, chess.engine.Limit(depth=depth))
        score = info["score"].white().score(mate_score=10000)
        if score is None or abs(score) > max_abs_eval:
            continue
        return fen, int(score)

    return None



# Binary I/O


def write_header(f: "BinaryIO", record_count: int) -> None:
    f.seek(0)
    f.write(struct.pack(HEADER_FORMAT, MAGIC, VERSION, record_count))


def write_record(f: "BinaryIO", fen: str, score_cp: int, result: float) -> None:
    f.write(fen.encode("ascii"))
    f.write(b"\n")
    f.write(struct.pack("<h", score_cp))   # int16 LE
    f.write(struct.pack("<e", result))     # float16 LE



# Entry point


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 6a: extract training positions from Lichess PGN files"
    )
    parser.add_argument(
        "--input", required=True,
        help="PGN file, .pgn.zst, or directory containing PGN files",
    )
    parser.add_argument(
        "--output", required=True,
        help="Output dataset .bin path",
    )
    parser.add_argument(
        "--min-elo", type=int, default=2200,
        help="Minimum Elo required for both players (default: 2200)",
    )
    parser.add_argument(
        "--min-ply", type=int, default=8,
        help="Skip positions occurring before this half-move number (default: 8)",
    )
    parser.add_argument(
        "--max-eval", type=int, default=1000,
        help="Skip positions with |eval| > this centipawn value (default: 1000)",
    )
    parser.add_argument(
        "--max-records", type=int, default=0,
        help="Stop after writing this many records; 0 = no limit (default: 0)",
    )
    parser.add_argument(
        "--stockfish", default="",
        help="Path to Stockfish binary for re-evaluation (optional; slow)",
    )
    parser.add_argument(
        "--stockfish-depth", type=int, default=10,
        help="Stockfish search depth when --stockfish is supplied (default: 10)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for random position sampling (default: 42)",
    )
    parser.add_argument(
        "--progress-every", type=int, default=10_000,
        help="Print a progress line every N games (default: 10000)",
    )
    parser.add_argument(
        "--samples-per-game", type=int, default=1,
        help="Maximum positions to sample per game (default: 1)",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)

    source = Path(args.input)
    if not source.exists():
        sys.exit(f"Input not found: {source}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    engine = None
    if args.stockfish:
        try:
            import chess.engine as _ce
            engine = _ce.SimpleEngine.popen_uci(args.stockfish)
            print(f"Stockfish loaded: {args.stockfish}", file=sys.stderr)
        except Exception as exc:
            sys.exit(f"Failed to launch Stockfish at {args.stockfish!r}: {exc}")

    games_seen = 0
    games_accepted = 0
    record_count = 0

    with open(out_path, "wb") as out:
        out.write(b"\x00" * HEADER_SIZE)  # placeholder; overwritten after all records

        try:
            for pgn_path in iter_pgn_files(source):
                print(f"Reading {pgn_path} ...", file=sys.stderr)
                pgn_file = open_pgn_source(pgn_path)

                try:
                    while True:
                        game = chess.pgn.read_game(pgn_file)
                        if game is None:
                            break

                        games_seen += 1
                        if games_seen % args.progress_every == 0:
                            print(
                                f"  games={games_seen:,}  "
                                f"accepted={games_accepted:,}  "
                                f"records={record_count:,}",
                                file=sys.stderr,
                            )

                        # Filter: player Elo.
                        try:
                            w_elo = int(game.headers.get("WhiteElo") or 0)
                            b_elo = int(game.headers.get("BlackElo") or 0)
                        except ValueError:
                            continue
                        if w_elo < args.min_elo or b_elo < args.min_elo:
                            continue

                        # Filter: game must have a decisive/draw result.
                        result_str = game.headers.get("Result", "*")
                        result_val = RESULT_MAP.get(result_str)
                        if result_val is None:
                            continue

                        # Sample one or more positions.
                        if engine is not None:
                            choice = collect_and_rescore_with_stockfish(
                                game, engine, args.stockfish_depth,
                                args.min_ply, args.max_eval, rng,
                            )
                            choices = [choice] if choice is not None else []
                        else:
                            candidates = collect_candidates(
                                game, args.min_ply, args.max_eval
                            )
                            if not candidates:
                                continue
                            k = min(args.samples_per_game, len(candidates))
                            choices = rng.sample(candidates, k)

                        if not choices:
                            continue

                        games_accepted += 1
                        for fen, score_cp in choices:
                            write_record(out, fen, score_cp, result_val)
                            record_count += 1

                        if args.max_records and record_count >= args.max_records:
                            break
                finally:
                    pgn_file.close()

                if args.max_records and record_count >= args.max_records:
                    break

        except KeyboardInterrupt:
            print("\nInterrupted — writing partial header.", file=sys.stderr)

        finally:
            # Always write the correct count even if interrupted.
            write_header(out, record_count)

    if engine is not None:
        engine.quit()

    print(
        f"Done.  games_seen={games_seen:,}  "
        f"games_accepted={games_accepted:,}  "
        f"records={record_count:,}  "
        f"-> {out_path}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
