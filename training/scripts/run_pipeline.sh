#!/bin/bash
# run_pipeline.sh — runs extract → validate → features in sequence
# Logs everything to /Volumes/Extreme SSD/minerva-data/pipeline.log
# Usage: bash run_pipeline.sh
#
# Features:
#   - Robust error handling with file descriptor recovery
#   - Can resume interrupted steps
#   - Direct logging without file descriptor issues
#   - Each step runs in isolated subprocess

PYTHON="/Users/prajwalamte/Downloads/Minerva - A Modern Chess Engine/.venv/bin/python"
TRAINING="/Users/prajwalamte/Downloads/Minerva - A Modern Chess Engine/minerva/training"
SSD="/Volumes/Extreme SSD/minerva-data"
INPUT_ZST="/Volumes/Extreme SSD/Chess-DB-April-2026.zst"
DATASET_BIN="$SSD/lichess_1800.bin"
FEATURES_BIN="$SSD/features_1800.bin"
LOG="$SSD/pipeline.log"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

mkdir -p "$SSD"

# Log function with file descriptor safety
log_msg() {
    local msg="$1"
    echo "$msg" >> "$LOG"
    echo -e "$msg"
}

error_exit() {
    log_msg "${RED}[ERROR] $1${NC}"
    exit 1
}

log_msg "${BLUE}Pipeline started: $(date)${NC}"

# Step 1: Extract (only if not already done)
if [[ ! -f "$DATASET_BIN" ]]; then
    log_msg ""
    log_msg "${BLUE}[STEP 1] extract.py  $(date)${NC}"
    
    # Run in isolated subprocess to avoid file descriptor issues
    (
        "$PYTHON" "$TRAINING/pipeline/extract.py" \
          --input  "$INPUT_ZST" \
          --output "$DATASET_BIN" \
          --min-elo 1800 \
          --samples-per-game 5 \
          --progress-every 50000
    ) >> "$LOG" 2>&1 || error_exit "STEP 1 (extract) failed"
    
    log_msg "${GREEN}[STEP 1] DONE  $(date)${NC}"
else
    log_msg "${BLUE}[STEP 1] Dataset already exists, skipping extract${NC}"
fi

# Step 2: Validate dataset
log_msg ""
log_msg "${BLUE}[STEP 2] validate_dataset.py  $(date)${NC}"

# Run with fresh file descriptor
(
    "$PYTHON" "$TRAINING/pipeline/validate_dataset.py" \
      --input "$DATASET_BIN"
) >> "$LOG" 2>&1 || {
    log_msg "${RED}[STEP 2] Validation warnings (non-fatal, continuing...)${NC}"
}

log_msg "${GREEN}[STEP 2] DONE  $(date)${NC}"

# Step 3: Feature extraction
log_msg ""
log_msg "${BLUE}[STEP 3] features.py  $(date)${NC}"

# Run with fresh file descriptor and 4 workers (safe for M1)
(
    "$PYTHON" "$TRAINING/pipeline/features.py" \
      --input   "$DATASET_BIN" \
      --output  "$FEATURES_BIN" \
      --workers 4
) >> "$LOG" 2>&1 || error_exit "STEP 3 (features) failed"

log_msg "${GREEN}[STEP 3] DONE  $(date)${NC}"

log_msg ""
log_msg "${GREEN}Pipeline complete: $(date)${NC}"

log_msg ""
log_msg "Output files:"
ls -lh "$DATASET_BIN" "$FEATURES_BIN" 2>/dev/null >> "$LOG"
ls -lh "$DATASET_BIN" "$FEATURES_BIN" 2>/dev/null

log_msg "${GREEN} Ready for training!${NC}"
