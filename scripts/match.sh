#!/bin/bash
# scripts/match.sh — fixed-length match between two option sets of one binary
#
#   bash scripts/match.sh ENGINE GAMES "Opt=val Opt=val" ["Opt=val ..."]
#
# The first option set is "A", the second (default: none) is "B".  Prints the
# final result block.  Env: FASTCHESS, OPENINGS (.epd), TC (5+0.05), CONC (6).
set -euo pipefail
ENGINE=${1:?usage: match.sh ENGINE GAMES \"optsA\" [\"optsB\"]}
GAMES=${2:?games}
A=(); for o in ${3:-}; do A+=("option.$o"); done
B=(); for o in ${4:-}; do B+=("option.$o"); done
FASTCHESS=${FASTCHESS:-fastchess}
OPENINGS=${OPENINGS:?set OPENINGS to an .epd file}
if command -v caffeinate >/dev/null; then caffeinate -ims -w $$ & fi
exec "$FASTCHESS" \
  -engine cmd="$ENGINE" name=A ${A[@]+"${A[@]}"} \
  -engine cmd="$ENGINE" name=B ${B[@]+"${B[@]}"} \
  -each tc=${TC:-5+0.05} proto=uci \
  -openings file="$OPENINGS" format=epd order=random \
  -games 2 -rounds $(( GAMES / 2 )) -repeat -concurrency ${CONC:-6} \
  -draw movenumber=40 movecount=8 score=10 -resign movecount=4 score=600 -recover
