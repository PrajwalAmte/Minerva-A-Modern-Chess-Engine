#!/bin/bash
# training/selfplay.sh — Phase 6e: Self-Play Data Generation
#
# Generates self-play games using cutechess-cli at fixed depth, writing
# results to a PGN file for Stockfish rescoring by rescore.py.
#
# Requirements:
#   - cutechess-cli in PATH  (https://github.com/cutechess/cutechess)
#   - ./build/minerva compiled in Release mode
#
# Usage:
#   bash selfplay.sh --round 1
#   bash selfplay.sh --round 2 --games 5000000 --depth 8 --engine ../build/minerva
#   bash selfplay.sh --help
#
# Outputs:
#   selfplay_r<N>.pgn    — PGN of generated games (fed into rescore.py)
#   selfplay_r<N>.log    — cutechess-cli stdout/stderr log

set -euo pipefail

# Defaults
ROUND=1
GAMES=10000000
DEPTH=8
CONCURRENCY=4
HASH_MB=64
ENGINE=""
OUTPUT_DIR="."
BOOK=""

# Argument parsing
usage() {
    cat <<EOF
Usage: bash selfplay.sh [OPTIONS]

Options:
  --round N          Bootstrap round number (default: 1)
  --games N          Number of games to generate (default: 10,000,000)
  --depth N          Search depth per move (default: 8)
  --concurrency N    Parallel games (default: 4; use <= CPU cores / 2)
  --hash MB          Hash table size per engine in MB (default: 64)
  --engine PATH      Path to minerva binary (default: ../build/minerva
                     relative to training/ directory)
  --output DIR       Directory for output files (default: current directory)
  --book FILE        Opening book .epd/.pgn file (optional but recommended)
  --help             Show this help
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --round)       ROUND="$2";       shift 2 ;;
        --games)       GAMES="$2";       shift 2 ;;
        --depth)       DEPTH="$2";       shift 2 ;;
        --concurrency) CONCURRENCY="$2"; shift 2 ;;
        --hash)        HASH_MB="$2";     shift 2 ;;
        --engine)      ENGINE="$2";      shift 2 ;;
        --output)      OUTPUT_DIR="$2";  shift 2 ;;
        --book)        BOOK="$2";        shift 2 ;;
        --help)        usage ;;
        *)             echo "Unknown option: $1"; usage ;;
    esac
done

# Resolve paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -z "$ENGINE" ]]; then
    ENGINE="$REPO_ROOT/build/minerva"
fi

PGN_OUT="$OUTPUT_DIR/selfplay_r${ROUND}.pgn"
LOG_OUT="$OUTPUT_DIR/selfplay_r${ROUND}.log"

mkdir -p "$OUTPUT_DIR"

# Sanity checks
if ! command -v cutechess-cli &>/dev/null; then
    echo "ERROR: cutechess-cli not found in PATH."
    echo "  Install from: https://github.com/cutechess/cutechess/releases"
    exit 1
fi

if [[ ! -x "$ENGINE" ]]; then
    echo "ERROR: engine not found or not executable: $ENGINE"
    echo "  Build with: cd '$REPO_ROOT' && cmake --build build --config Release"
    exit 1
fi

# Run
echo "Self-play round ${ROUND}"
echo "  Engine:      $ENGINE"
echo "  Games:       $GAMES"
echo "  Depth:       $DEPTH"
echo "  Concurrency: $CONCURRENCY"
echo "  Output PGN:  $PGN_OUT"
echo ""

BOOK_ARGS=()
if [[ -n "$BOOK" ]]; then
    if [[ ! -f "$BOOK" ]]; then
        echo "WARNING: book file not found: $BOOK — running without opening book"
    else
        # cutechess-cli accepts both .epd and .pgn opening books
        ext="${BOOK##*.}"
        BOOK_ARGS=(-openings "file=$BOOK" format="$ext" policy=round)
        echo "  Opening book: $BOOK"
    fi
fi

cutechess-cli \
    -engine "cmd=$ENGINE" name=minerva_r${ROUND}_w \
             "option.Hash=${HASH_MB}" \
    -engine "cmd=$ENGINE" name=minerva_r${ROUND}_b \
             "option.Hash=${HASH_MB}" \
    -each tc=inf "depth=$DEPTH" \
    -games "$GAMES" \
    -concurrency "$CONCURRENCY" \
    -recover \
    -pgnout "$PGN_OUT" \
    "${BOOK_ARGS[@]}" \
    2>&1 | tee "$LOG_OUT"

echo ""
echo "Done. PGN written to: $PGN_OUT"
echo "Next step: python rescore.py --input '$PGN_OUT' --output selfplay_r${ROUND}.bin"
