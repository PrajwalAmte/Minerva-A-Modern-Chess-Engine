#!/bin/bash
# finish_pipeline.sh — Complete step 2 & 3 if extract already done
# Use this to recover from pipeline failures
#
# Usage: bash finish_pipeline.sh

PYTHON="/Users/prajwalamte/Downloads/Minerva - A Modern Chess Engine/.venv/bin/python"
TRAINING="/Users/prajwalamte/Downloads/Minerva - A Modern Chess Engine/minerva/training"
SSD="/Volumes/Extreme SSD/minerva-data"
DATASET_BIN="$SSD/lichess_1800.bin"
FEATURES_BIN="$SSD/features_1800.bin"
LOG="$SSD/pipeline.log"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

log_msg() {
    local msg="$1"
    echo "$msg" >> "$LOG"
    echo -e "$msg"
}

error_exit() {
    log_msg "${RED}[ERROR] $1${NC}"
    exit 1
}

# Check if extract completed
if [[ ! -f "$DATASET_BIN" ]]; then
    error_exit "Dataset not found: $DATASET_BIN - Run full pipeline first"
fi

log_msg ""
log_msg "${BLUE}Resuming pipeline from step 2...${NC}"

# Step 2: Validate dataset
log_msg ""
log_msg "${BLUE}[STEP 2] validate_dataset.py  $(date)${NC}"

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
