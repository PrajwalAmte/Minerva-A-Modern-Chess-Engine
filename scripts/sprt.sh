#!/bin/bash
# scripts/sprt.sh — SPRT test: is NEW stronger than BASE?
#
# Usage:
#   bash scripts/sprt.sh NEW_BINARY BASE_BINARY [OPENINGS.epd|.pgn]
#
# Env overrides: TC (default 8+0.08), HASH (16), CONC (default: cores-1),
#                ELO0 (0), ELO1 (3), ROUNDS (20000), NNUE (path, optional)
#
# Requires fastchess (preferred) or cutechess-cli in PATH.
# Tip: keep a copy of the last accepted build as BASE:
#   cp build/minerva ~/minerva-base
set -euo pipefail

NEW=${1:?usage: sprt.sh NEW BASE [openings]}
BASE=${2:?usage: sprt.sh NEW BASE [openings]}
OPEN=${3:-}
TC=${TC:-8+0.08}
HASH=${HASH:-}   # empty = engine default (64 MB). NOTE: pre-fix builds crash on setoption Hash
CONC=${CONC:-$(( $(sysctl -n hw.ncpu 2>/dev/null || nproc) - 1 ))}
ELO0=${ELO0:-0}
ELO1=${ELO1:-3}
ROUNDS=${ROUNDS:-20000}
NNUE=${NNUE:-}
[ "$CONC" -lt 1 ] && CONC=1

OPTS_NEW=()
[ -n "$HASH" ] && OPTS_NEW+=(option.Hash=$HASH)
[ -n "$NNUE" ] && OPTS_NEW+=("option.NNUEFile=$NNUE")

# A sleeping machine shows up as time forfeits in every running game, so block
# idle sleep for the duration of the match (macOS; a closed lid still sleeps).
if command -v caffeinate >/dev/null; then caffeinate -ims -w $$ & fi

if command -v fastchess >/dev/null; then
  OPENARGS=()
  if [ -n "$OPEN" ]; then
    fmt=epd; [[ "$OPEN" == *.pgn ]] && fmt=pgn
    OPENARGS=(-openings file="$OPEN" format=$fmt order=random)
  fi
  exec fastchess \
    -engine cmd="$NEW"  name=new  ${OPTS_NEW[@]+"${OPTS_NEW[@]}"} \
    -engine cmd="$BASE" name=base ${OPTS_NEW[@]+"${OPTS_NEW[@]}"} \
    -each tc=$TC proto=uci \
    "${OPENARGS[@]}" -games 2 -rounds $ROUNDS -repeat -concurrency $CONC \
    -sprt elo0=$ELO0 elo1=$ELO1 alpha=0.05 beta=0.05 \
    -draw movenumber=40 movecount=8 score=10 \
    -resign movecount=4 score=600 -recover -pgnout file=sprt_games.pgn
elif command -v cutechess-cli >/dev/null; then
  OPENARGS=()
  if [ -n "$OPEN" ]; then
    fmt=epd; [[ "$OPEN" == *.pgn ]] && fmt=pgn
    OPENARGS=(-openings file="$OPEN" format=$fmt order=random policy=round)
  fi
  exec cutechess-cli \
    -engine cmd="$NEW"  name=new  ${HASH:+option.Hash=$HASH} \
    -engine cmd="$BASE" name=base ${HASH:+option.Hash=$HASH} \
    -each proto=uci tc=$TC \
    "${OPENARGS[@]}" -games 2 -rounds $ROUNDS -repeat -concurrency $CONC \
    -sprt elo0=$ELO0 elo1=$ELO1 alpha=0.05 beta=0.05 \
    -draw movenumber=40 movecount=8 score=10 \
    -resign movecount=4 score=600 -recover -pgnout sprt_games.pgn
else
  echo "Install fastchess (https://github.com/Disservin/fastchess) or cutechess-cli first." >&2
  exit 1
fi
