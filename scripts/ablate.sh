#!/bin/bash
# scripts/ablate.sh — what is each search technique worth?
#
#   bash scripts/ablate.sh ENGINE [GAMES]
#
# For every toggle, plays "technique OFF" against the full engine.  A negative
# Elo for A means the technique earns its keep; a positive one means it hurts.
# Results are appended to $OUT (default ablation.txt).  Same env as match.sh.
set -uo pipefail
ENGINE=${1:?usage: ablate.sh ENGINE [GAMES]}
GAMES=${2:-600}
OUT=${OUT:-ablation.txt}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for f in NullMove LMR LMP ReverseFutility Razoring SEEPruning ProbCut SingularExt IID; do
  grep -q "^$f " "$OUT" 2>/dev/null && continue        # resume after interruption
  res=$(bash "$HERE/match.sh" "$ENGINE" "$GAMES" "$f=0" 2>/dev/null)
  elo=$(grep '^Elo:' <<<"$res" | tail -1)
  games=$(grep '^Games:' <<<"$res" | tail -1)
  echo "$f off -> $elo | $games" | tee -a "$OUT"
done
