#!/bin/bash
# scripts/full_run.sh — self-play data -> merged features -> training -> export
#
#   caffeinate -ims bash scripts/full_run.sh
#
# Phases (each is skipped if its marker file exists, so the script can be
# re-run after an interruption; training resumes from last.pt):
#   1. datagen   7 processes x 4.3M positions (5000 nodes/move, built-in network)
#   2. merge     shards -> features.bin
#   3. train     HalfKP 40960-512-32-1, 20 epochs, cosine LR, early stopping
#   4. export    quantize best.pt -> minerva.nnue, verify against the engine
#
# Everything lives in $DATA (default ~/minerva-data/run), outside the repo.
set -uo pipefail

DATA=${DATA:-$HOME/minerva-data/run}
BIN=${BIN:-$HOME/minerva-data/bin}
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-python3}                       # a Python with torch, numpy, chess
TRAIN="$ROOT/training"
PER_PROC=${PER_PROC:-4300000}
PROCS=${PROCS:-7}
NODES=${NODES:-5000}
EPOCHS=${EPOCHS:-20}
mkdir -p "$DATA"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$DATA/run.log"; }

log "=== full run start: data=$DATA procs=$PROCS per_proc=$PER_PROC nodes=$NODES epochs=$EPOCHS ==="

# 1. data generation
if [[ ! -f "$DATA/.datagen_done" ]]; then
  attempt=$(ls "$DATA"/datagen_log_* 2>/dev/null | wc -l | tr -d ' ')
  base=$(( 10 + attempt * 20 ))          # fresh seeds on a re-run so no shard is overwritten
  log "phase 1: datagen (attempt $attempt, seeds $((base+1))..$((base+PROCS)))"
  pids=()
  for i in $(seq 1 $PROCS); do
    seed=$((base + i))
    nice -n 10 "$BIN/datagen" --out "$DATA/shard" --seed $seed --nodes $NODES \
        --positions $PER_PROC 2> "$DATA/datagen_log_${attempt}_$seed.txt" &
    pids+=($!)
  done
  fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
  [[ $fail -eq 0 ]] || { log "datagen FAILED"; exit 1; }
  touch "$DATA/.datagen_done"; log "phase 1 done: $(ls "$DATA"/shard_*.bin | wc -l | tr -d ' ') shards"
fi

# 2. merge
if [[ ! -f "$DATA/.merge_done" ]]; then
  log "phase 2: merge"
  "$PY" "$TRAIN/utils/merge_shards.py" --out "$DATA/features.bin" --glob "$DATA/shard_*.bin" 2>&1 | tee -a "$DATA/run.log" \
     || { log "merge FAILED"; exit 1; }
  rm -f "$DATA"/shard_*.bin               # merged; saves about 4 GB
  touch "$DATA/.merge_done"
fi

# 3. train
if [[ ! -f "$DATA/.train_done" ]]; then
  log "phase 3: train"
  "$PY" "$TRAIN/core/train.py" --data "$DATA/features.bin" --run-dir "$DATA/train" \
      --epochs $EPOCHS --batch-size 16384 --lr 1e-3 --val-split 0.01 --patience 3 \
      --score-lambda 0.75 --auto-resume >> "$DATA/train_stdout.log" 2>&1 \
     || { log "train FAILED (see train_stdout.log); re-run to resume"; exit 1; }
  touch "$DATA/.train_done"; log "phase 3 done"
fi

# 4. export + verify
log "phase 4: quantize + verify"
"$PY" "$TRAIN/utils/quantize.py" --checkpoint "$DATA/train/best.pt" --output "$DATA/minerva.nnue" 2>&1 | tail -3 | tee -a "$DATA/run.log"
"$PY" "$TRAIN/utils/verify.py" --bin "$DATA/minerva.nnue" --checkpoint "$DATA/train/best.pt" \
      --engine "$BIN/explain" 2>&1 | tail -8 | tee -a "$DATA/run.log"
log "=== full run complete: $DATA/minerva.nnue ==="
