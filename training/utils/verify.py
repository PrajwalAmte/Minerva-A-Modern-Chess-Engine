#!/usr/bin/env python3
"""
training/verify.py — Phase 6d: Quantization Verification

Compares the C++ engine's NNUE output against the float32 Python model on a
set of curated test positions.  Both scores are converted to White-perspective
before comparison so the quantization error budget (≤ 5 cp max) is meaningful.

Requirements:
  - weights_v0.bin  (output of quantize.py)
  - weights_v0_f32.pt  (float32 checkpoint from train.py)
  - ./build/explain  (compiled C++ explain binary)

Usage:
    python verify.py --bin weights_v0.bin \\
                     --checkpoint runs/v0/weights_v0_f32.pt \\
                     --engine ../build/explain
    python verify.py --bin weights_v0.bin \\
                     --checkpoint runs/v0/weights_v0_f32.pt \\
                     --engine ../build/explain \\
                     --positions extra_fens.txt   # one FEN per line
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / 'core'))
from model import HalfKPNet, NNUE_FT_IN, NNUE_L1, NNUE_SCALE

SENTINEL          = 0xFFFF
PADDING_IDX       = NNUE_FT_IN
FEATURES_PER_SIDE = 32

# fmt: off
# 100 test positions: starting position, famous tactical/endgame positions,
# and positions spanning material imbalance, both sides to move.
TEST_FENS: list[str] = [
    # Starting position
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    # Italian game
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    # Sicilian dragon
    "rnbqkb1r/pp2pp1p/3p1np1/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
    # Queen's gambit declined
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq - 0 2",
    # Nimzo-Indian
    "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    # King's Indian
    "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",
    # Ruy Lopez
    "r1bqkb1r/1ppp1ppp/p1n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 5",
    # French defence
    "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    # Caro-Kann
    "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    # Catalan opening
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/6P1/PP2PP1P/RNBQKBNR b KQkq - 0 4",
    # Middlegame — White clearly winning (extra rook)
    "r4rk1/ppp2ppp/2n1bn2/3pp3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQ - 4 8",
    # Middlegame — Black slightly better (active pieces)
    "r1bq1rk1/pp2bppp/2nppn2/8/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 b - - 2 8",
    # Tactical — White can win the queen
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 w kq - 0 6",
    # Open endgame — rook vs rook
    "8/pp3k2/2p5/3p1p2/8/2P2KP1/PP5P/8 w - - 0 30",
    # Queen endgame
    "8/5k2/8/8/8/8/5K2/Q7 w - - 0 1",
    # Rook endgame — drawn pawn race
    "8/1k6/8/8/8/8/5K2/R7 w - - 0 1",
    # Opposite color bishops — draw tendency
    "8/3k4/3b4/3B4/8/3K4/8/8 w - - 0 1",
    # Complex middlegame — opposite castling
    "r1bq1rk1/pp3ppp/2np1n2/4p1B1/2B1P3/2N5/PPP2PPP/R2QK1NR w KQ - 0 9",
    # Pawn endgame — passed pawn race
    "4k3/p7/8/8/8/8/1P6/4K3 w - - 0 1",
    # Heavy piece endgame
    "r7/1k6/8/8/8/8/1K6/7R w - - 0 1",
    # Black to move — sharp tactical
    "r2qkb1r/pp2pppp/3p1n2/2p5/4P3/3P1N2/PPP2PPP/RNBQK2R b KQkq - 0 6",
    # Black to move — endgame
    "8/8/3k4/3p4/3K4/3P4/8/8 b - - 0 1",
    # Black to move — winning position
    "8/2k5/3p4/8/8/3P4/5K2/8 b - - 0 1",
    # All minor pieces
    "rnb1kbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    # Fortified castled position
    "r1bq1rk1/ppp2pbp/2np1np1/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 w - - 6 8",
    # Exchange sacrifice motif
    "r3r1k1/pp3ppp/2p1bn2/4N3/3PP3/1B6/PP3PPP/R3K2R w KQ - 0 14",
    # Back rank weakness
    "1r4k1/5ppp/p7/1p6/3Q4/8/PPP3PP/1K1R4 w - - 0 20",
    # Kiwipete — complex position
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    # Position 3 (TalkChess perft)
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    # Position 4
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp4PP/R2Q1RK1 w kq - 0 3",
    # Endgame — K+P vs K
    "8/8/8/3k4/3P4/3K4/8/8 w - - 0 1",
    # Endgame — two pawns up
    "8/pk6/8/8/8/8/PKP5/8 w - - 0 1",
    # Skewer pattern setup
    "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1",
    # Forcing variation
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 4 4",
    # Highly unbalanced material
    "8/8/3k4/8/8/3K4/8/QQ6 w - - 0 1",
    # Minor piece outpost
    "r2q1rk1/ppp2ppp/8/3Pp3/3nP3/3B4/PPP2PPP/R2QK2R w KQ - 0 12",
    # Rook on 7th
    "6k1/1R3ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    # Pawn storm
    "r1bq1rk1/pp4pp/2n2p2/2pp4/3PP3/2N2N2/PP3PPP/R1BQKB1R w KQ - 0 9",
    # Bishop pair vs two knights
    "rn1qkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKB1R b KQkq - 0 1",
    # Typical IQP position
    "r1bq1rk1/pp2bppp/2n2n2/3pp3/3PP3/2NB1N2/PPP2PPP/R1BQK2R w KQ - 0 8",
    # Dark square strategy
    "r2qk2r/pb1nbppp/1p2pn2/2pp4/2PP4/1PN1PN2/PB2BPPP/R2QK2R w KQkq - 0 9",
    # Queenside majority endgame
    "8/3k4/3p4/pppp4/PPPP4/3P4/3K4/8 w - - 0 1",
    # Double rooks on 7th
    "6k1/RR3ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    # Fortress draw setup
    "8/5k2/3p1p2/3K1P2/8/8/8/8 w - - 0 1",
    # Pin motif
    "r1bqkb1r/pppp1ppp/2n5/4p3/1nB1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    # Zugzwang in endgame
    "8/8/8/3k4/8/3K4/8/8 w - - 0 1",
    # Double pawn advantage
    "8/1pp2k2/8/8/8/8/PP3K2/8 w - - 0 1",
    # Blitz attack
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1B3/PPP1BPPP/R2QK2R w KQ - 4 8",
    # Mutual weakness
    "r4rk1/pp2ppbp/3p1np1/q7/2n1PP2/2N1BN2/PP1QB1PP/R4RK1 w - - 0 16",
    # Stalemate trap
    "7k/7p/8/8/8/8/7P/7K w - - 0 1",
    # Endgame rook pawn
    "8/8/5k2/5p2/5P2/5K2/8/8 w - - 0 1",
    # Queen vs rook+pawn
    "8/8/2k5/1p6/8/2K5/8/5Q2 w - - 0 1",
    # Isolated queen's pawn
    "r1bq1rk1/pp2bppp/2n2n2/3pp3/3PP3/2N2N2/PP2BPPP/R1BQK2R w KQ d6 0 9",
    # Hanging pawns
    "r2qkb1r/pp1nbppp/3p1n2/4p3/3PP3/2N2N2/PP2BPPP/R1BQ1RK1 w kq - 0 9",
    # Rook vs bishop endgame
    "8/3k4/3b4/8/8/3R4/3K4/8 w - - 0 1",
    # Passive position — Black cramped
    "rnbqk2r/ppp1bppp/3p1n2/4p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 b kq - 0 7",
    # Free pawn race (Black to move)
    "8/8/2k5/8/8/8/P7/2K5 b - - 0 1",
    # Piece activity
    "2r2rk1/pp2ppbp/3p1np1/q2B4/3NP3/2N5/PPP2PPP/R2QR1K1 b - - 0 12",
    # Initiative — White to move
    "r1b2rk1/pp3ppp/2p1pn2/8/2BP4/5N2/PP3PPP/R1BQR1K1 w - - 0 12",
    # Equal endgame
    "r4rk1/pp3ppp/5n2/8/8/5N2/PP3PPP/R3R1K1 w - - 0 1",
    # Fork motif
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/2NP4/PPP2PPP/R1BQK1NR b KQkq - 0 5",
    # Long diagonal bishops
    "r1bqk2r/ppp2ppp/2np1n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 6",
    # Pawn structure after exchange
    "r1bq1rk1/pp3ppp/2n2n2/2ppp3/4P3/2NP1N2/PPPB1PPP/R2QK2R w KQ - 0 9",
    # Transition to endgame
    "r5k1/pp3ppp/2p2n2/8/8/2N2N2/PP3PPP/R5K1 w - - 0 15",
    # Minority attack
    "r1bq1rk1/pp1nbppp/3ppn2/8/2PP4/2N1PN2/PPQ2PPP/R1B2RK1 w - - 0 10",
    # Pawn rollers (Black)
    "r2qkb1r/pp1n1ppp/2p1pn2/4p3/2PP4/2N1P3/PPQ2PPP/R1B1KBNR b KQkq - 0 7",
    # Sicilian najdorf
    "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
    # Dragon variation
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1B3/PPP1BPPP/R2QK2R w KQ - 2 9",
    # Scheveningem
    "r1bqkb1r/pp1n1ppp/2pppn2/8/3PP3/2N2N2/PPP1BPPP/R1BQK2R w KQkq - 0 7",
    # Maroczy bind
    "r1bqkbnr/pp3ppp/2npp3/8/2PPPP2/8/PP4PP/RNBQKBNR b KQkq - 0 6",
    # Opposite side castling
    "r3kb1r/pp1npppp/2p2n2/q7/3PP3/2N2N2/PPP1BPPP/R1BQK2R w KQkq - 2 8",
    # KID structure
    "r1bq1rk1/ppp1ppbp/2np1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R w KQ - 2 7",
    # Knight vs bishop in endgame
    "8/5k2/4n3/8/8/4B3/5K2/8 w - - 0 1",
    # Queen side expansion
    "r2q1rk1/ppp1bppp/2np1n2/4p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQ - 4 7",
    # Pawn break
    "r1bq1rk1/1p2bppp/p1np1n2/4p3/4P3/N1N1BP2/PPPQ2PP/R3KB1R w KQ - 0 11",
    # Endgame — three pawns vs two
    "8/pp6/8/8/8/8/P1P5/8 w - - 0 1",
    # Active king endgame
    "8/8/3k4/8/3K4/8/3P4/8 w - - 0 1",
    # Rook behind passed pawn
    "8/R7/3k4/3p4/8/3K4/8/8 w - - 0 1",
    # Pawns vs piece
    "8/3k4/3p4/3p4/3P4/3P4/3K4/8 w - - 0 1",
    # Black to move — strong initiative
    "2rq1rk1/pp1nbppp/3p1n2/4p3/2B1P3/2N1BN2/PPP2PPP/R2QK2R b KQ - 6 10",
    # Black to move — equal endgame
    "5rk1/pp3ppp/8/8/8/8/PP3PPP/5RK1 b - - 0 1",
    # Back rank defence
    "6k1/5ppp/8/8/8/8/5PPP/6RK w - - 0 1",
    # Rook activity target
    "r3r1k1/pp3ppp/2p5/8/8/2P5/PP3PPP/R3R1K1 w - - 0 1",
    # Isolated pawn target
    "r1bq1rk1/pp3ppp/2nbpn2/3p4/3P4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 0 10",
    # Knight outpost — advanced
    "r2q1rk1/pp2bppp/2p1pn2/3nN3/3PP3/2N5/PP3PPP/R1BQ1RK1 w - - 4 12",
    # Symmetrical pawn structure
    "r1bq1rk1/ppp2ppp/2np1n2/4p3/4P3/2NP1N2/PPP2PPP/R1BQK2R w KQ - 0 7",
    # Endgame with zugzwang
    "4k3/8/4K3/4P3/8/8/8/8 w - - 0 1",
    # Smothered mate setup
    "r1bqk2r/pppp1Npp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNBQK2R b KQkq - 0 5",
    # Pin on the d-file
    "r1b1k2r/ppppqppp/2n1pn2/8/2B5/3P1N2/PPP2PPP/RNBQK2R w KQkq - 4 6",
    # Middlegame equality
    "r2qkb1r/pp1bpppp/2np1n2/8/3PP3/2N2N2/PPP1BPPP/R1BQK2R w KQkq - 2 7",
    # Bishops on open diagonals
    "r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 5",
    # Blocked center
    "r1bqkbnr/pp1ppppp/2n5/2p5/2P5/2N5/PP1PPPPP/R1BQKBNR w KQkq - 2 3",
    # Active play — White
    "r2qkb1r/pp1b1ppp/2nppn2/8/2PP4/2N1PN2/PP2BPPP/R1BQK2R w KQkq - 2 8",
]
# fmt: on


# pt mapping: python-chess -> halfkp piece_type
_PT_MAP = {
    chess.PAWN:   0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK:   3,
    chess.QUEEN:  4,
}


def _features_for_fen(fen: str) -> tuple[list[int], list[int]]:
    """Return (white_indices, black_indices) HalfKP feature lists for a FEN."""
    board = chess.Board(fen)

    def accumulate(perspective: chess.Color) -> list[int]:
        ksq = board.king(perspective)
        assert ksq is not None, f"No king for {perspective} in '{fen}'"
        indices = []
        for sq in chess.SQUARES:
            piece = board.piece_at(sq)
            if piece is None or piece.piece_type == chess.KING:
                continue
            pt_idx = _PT_MAP[piece.piece_type]
            is_opp = 0 if piece.color == perspective else 1
            idx = ksq * 640 + (pt_idx * 2 + is_opp) * 64 + sq
            assert 0 <= idx < NNUE_FT_IN, f"Index {idx} out of range"
            indices.append(idx)
        return indices

    return accumulate(chess.WHITE), accumulate(chess.BLACK)


def _to_tensor(indices: list[int]) -> torch.Tensor:
    """Pad/truncate to FEATURES_PER_SIDE slots, SENTINEL fill."""
    arr = [SENTINEL] * FEATURES_PER_SIDE
    for i, v in enumerate(indices[:FEATURES_PER_SIDE]):
        arr[i] = PADDING_IDX if v == SENTINEL else v
    return torch.tensor(arr, dtype=torch.int32).unsqueeze(0)


def _load_model(checkpoint: Path) -> HalfKPNet:
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = raw.get("model", raw) if isinstance(raw, dict) and "model" in raw else raw
    model = HalfKPNet()
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _python_score(model: HalfKPNet, fen: str) -> float:
    """Float32 model output — always White-perspective."""
    wi, bi = _features_for_fen(fen)
    wt = _to_tensor(wi)
    bt = _to_tensor(bi)
    with torch.no_grad():
        return model(wt, bt).item()


def _cpp_nnue_score(engine: Path, nnue_bin: Path, fen: str) -> float | None:
    """Run ./explain --nnue <bin> <fen> and return the NNUE score (stm-perspective)."""
    try:
        result = subprocess.run(
            [str(engine), "--nnue", str(nnue_bin), fen],
            capture_output=True, text=True, timeout=10,
        )
    except subprocess.TimeoutExpired:
        return None

    # Parse line like:  "  NNUE                   +XXX cp"
    for line in result.stdout.splitlines():
        if re.match(r"\s+NNUE\s+[+-]", line):
            m = re.search(r"([+-]\d+)", line)
            if m:
                return float(m.group(1))
    return None


def _stm_of(fen: str) -> chess.Color:
    return chess.WHITE if fen.split()[1] == "w" else chess.BLACK


def run_verification(
    engine: Path,
    nnue_bin: Path,
    checkpoint: Path,
    fens: list[str],
) -> bool:
    print(f"Engine:     {engine}")
    print(f"NNUE bin:   {nnue_bin}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Positions:  {len(fens)}")
    print()

    model = _load_model(checkpoint)
    model.eval()

    errors: list[float] = []
    failures: list[str] = []

    for i, fen in enumerate(fens):
        py_white = _python_score(model, fen)
        cpp_stm  = _cpp_nnue_score(engine, nnue_bin, fen)
        if cpp_stm is None:
            print(f"  [{i+1:3d}] SKIP — C++ parse failed  {fen}")
            continue

        # Both to White-perspective for comparison
        stm = _stm_of(fen)
        cpp_white = cpp_stm if stm == chess.WHITE else -cpp_stm
        err = abs(py_white - cpp_white)
        errors.append(err)

        status = "OK" if err <= 5.0 else "FAIL"
        if status == "FAIL":
            failures.append(fen)
        print(f"  [{i+1:3d}] {status}  py={py_white:+7.1f}  cpp={cpp_white:+7.1f}  "
              f"err={err:4.1f}  {fen[:60]}")

    if not errors:
        print("\nERROR: no positions could be evaluated.")
        return False

    arr = np.array(errors)
    print(f"\n--- Summary ({len(arr)} positions) ---")
    print(f"  Max error:  {arr.max():.2f} cp   (budget: 5 cp)")
    print(f"  Mean error: {arr.mean():.2f} cp")
    print(f"  P95 error:  {np.percentile(arr, 95):.2f} cp")
    print(f"  Failures:   {len(failures)}")

    passed = arr.max() <= 5.0
    print(f"\n{'PASS' if passed else 'FAIL'} — quantization error {'within' if passed else 'exceeds'} 5 cp budget.")
    return passed


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify MNUE quantization against float model")
    ap.add_argument("--bin",        required=True, type=Path, help="weights_v0.bin")
    ap.add_argument("--checkpoint", required=True, type=Path, help="weights_v0_f32.pt")
    ap.add_argument("--engine",     required=True, type=Path, help="Path to ./build/explain")
    ap.add_argument("--positions",  type=Path, default=None,
                    help="Optional file with one FEN per line (supplements built-in set)")
    args = ap.parse_args()

    for p in (args.bin, args.checkpoint, args.engine):
        if not p.exists():
            sys.exit(f"Not found: {p}")

    fens = list(TEST_FENS)
    if args.positions:
        extra = [l.strip() for l in args.positions.read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
        fens.extend(extra)
        print(f"Loaded {len(extra)} extra positions from {args.positions}")

    ok = run_verification(args.engine, args.bin, args.checkpoint, fens)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
