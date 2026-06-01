#!/bin/bash
# run_pipeline.sh — runs extract → validate → features in sequence
# Logs everything to /Volumes/Extreme SSD/minerva-data/pipeline.log
# Usage: bash run_pipeline.sh

set -e

PYTHON="/Users/prajwalamte/Downloads/Minerva - A Modern Chess Engine/.venv/bin/python"
TRAINING="/Users/prajwalamte/Downloads/Minerva - A Modern Chess Engine/minerva/training"
SSD="/Volumes/Extreme SSD/minerva-data"
INPUT_ZST="/Volumes/Extreme SSD/Chess-DB-April-2026.zst"
DATASET_BIN="$SSD/lichess_1800.bin"
FEATURES_BIN="$SSD/features_1800.bin"
LOG="$SSD/pipeline.log"

mkdir -p "$SSD"

echo "Pipeline started: $(date)"   | tee -a "$LOG"

# Step 1: Extract
echo "" | tee -a "$LOG"
echo "[STEP 1] extract.py  $(date)" | tee -a "$LOG"
"$PYTHON" "$TRAINING/extract.py" \
  --input  "$INPUT_ZST" \
  --output "$DATASET_BIN" \
  --min-elo 1800 \
  --samples-per-game 5 \
  --progress-every 50000 \
  2>&1 | tee -a "$LOG"

echo "[STEP 1] DONE  $(date)" | tee -a "$LOG"

# Step 2: Validate dataset
echo "" | tee -a "$LOG"
echo "[STEP 2] validate_dataset.py  $(date)" | tee -a "$LOG"
"$PYTHON" "$TRAINING/validate_dataset.py" \
  --input "$DATASET_BIN" \
  2>&1 | tee -a "$LOG"

echo "[STEP 2] DONE  $(date)" | tee -a "$LOG"

# Step 3: Feature extraction
echo "" | tee -a "$LOG"
echo "[STEP 3] features.py  $(date)" | tee -a "$LOG"
"$PYTHON" "$TRAINING/features.py" \
  --input   "$DATASET_BIN" \
  --output  "$FEATURES_BIN" \
  --workers 8 \
  2>&1 | tee -a "$LOG"

echo "[STEP 3] DONE  $(date)" | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "Pipeline complete: $(date)"   | tee -a "$LOG"

echo ""
echo "Output files:"
ls -lh "$DATASET_BIN" "$FEATURES_BIN" 2>/dev/null | tee -a "$LOG"
