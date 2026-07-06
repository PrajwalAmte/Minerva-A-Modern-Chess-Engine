#!/bin/bash
# scripts/train_background_m1.sh — Background Training for M1 Mac
#
# Launches NNUE training in the background with proper logging and monitoring.
# Designed for long-running training sessions on M1/M2/M3 Macs.
#
# Usage:
#   ./scripts/train_background_m1.sh /Volumes/ExternalSSD/features.bin runs/m1_v1
#   ./scripts/train_background_m1.sh /path/to/data.bin runs/session1 --resume runs/session1/last.pt
#
# Features:
#   - Runs training as background process
#   - Captures all output to log file
#   - Sends system notifications on milestones
#   - Low CPU priority (nice +10)
#   - Automatic resume on restart
#   - Easy progress monitoring
#
# Monitoring:
#   tail -f runs/m1_v1/training.log        # Watch live progress
#   cat runs/m1_v1/progress.log            # View formatted progress
#   cat runs/m1_v1/metrics.csv             # Epoch metrics
#   ./scripts/monitor_training.sh runs/m1_v1  # Interactive monitor

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Change to project root
cd "$PROJECT_ROOT"

# Help text
usage() {
    cat <<EOF
Usage: $0 <data-path> <run-dir> [training-args]

Arguments:
  data-path     Path to features.bin file (should be on external SSD)
  run-dir       Output directory for checkpoints and logs (should be on external SSD)
  training-args Additional arguments passed to train.py

Examples:
  # Start fresh training (everything on external SSD)
  $0 "/Volumes/Extreme SSD/minerva-data/features_2200.bin" "/Volumes/Extreme SSD/minerva-data/runs/v1"

  # Resume from checkpoint
  $0 "/Volumes/Extreme SSD/minerva-data/features_2200.bin" "/Volumes/Extreme SSD/minerva-data/runs/v1" --resume "/Volumes/Extreme SSD/minerva-data/runs/v1/last.pt"

  # Custom hyperparameters (on external SSD)
  $0 "/Volumes/Extreme SSD/minerva-data/features_2200.bin" "/Volumes/Extreme SSD/minerva-data/runs/aggressive" --epochs 20 --batch-size 4096 --lr 2e-3

  # Background with notifications (everything on external SSD)
  $0 "/Volumes/Extreme SSD/minerva-data/features_2200.bin" "/Volumes/Extreme SSD/minerva-data/runs/v1" --notify

Monitoring:
  tail -f "/Volumes/Extreme SSD/minerva-data/runs/v1/training.log"           # Live training output
  cat "/Volumes/Extreme SSD/minerva-data/runs/v1/progress.log"               # Formatted progress log
  ./scripts/monitor_training.sh "/Volumes/Extreme SSD/minerva-data/runs/v1" # Interactive monitor

Stop Training:
  kill \$(cat "/Volumes/Extreme SSD/minerva-data/runs/v1/train.pid")         # Graceful shutdown (saves checkpoint)
  pkill -f "train.py"                                                        # Force kill by name

EOF
}

# Check arguments
if [[ $# -lt 2 ]]; then
    usage
    exit 1
fi

DATA_PATH="$1"
RUN_DIR="$2"
shift 2
EXTRA_ARGS="$@"

# Validate data file
if [[ ! -f "$DATA_PATH" ]]; then
    echo -e "${RED}Error: Data file not found: $DATA_PATH${NC}" >&2
    exit 1
fi

# Create run directory
mkdir -p "$RUN_DIR"

# Resolve absolute paths
DATA_PATH="$(cd "$(dirname "$DATA_PATH")" && pwd)/$(basename "$DATA_PATH")"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"

# Log files
TRAINING_LOG="$RUN_DIR/training.log"
PID_FILE="$RUN_DIR/train.pid"
START_TIME_FILE="$RUN_DIR/start_time.txt"

# Check if already running
if [[ -f "$PID_FILE" ]]; then
    OLD_PID=$(cat "$PID_FILE")
    if ps -p "$OLD_PID" > /dev/null 2>&1; then
        echo -e "${YELLOW}Warning: Training appears to be already running (PID: $OLD_PID)${NC}"
        echo "To stop it: kill $OLD_PID"
        echo "To monitor it: tail -f $TRAINING_LOG"
        exit 1
    else
        echo -e "${YELLOW}Found stale PID file, removing...${NC}"
        rm "$PID_FILE"
    fi
fi

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: python3 not found in PATH${NC}" >&2
    exit 1
fi

# Check for required Python modules
echo -e "${BLUE}Checking Python dependencies...${NC}"
python3 -c "import torch; import numpy" 2>/dev/null || {
    echo -e "${RED}Error: Required Python packages not found (torch, numpy)${NC}" >&2
    echo "Install with: pip3 install torch numpy"
    exit 1
}

# Check MPS availability
if python3 -c "import torch; exit(0 if torch.backends.mps.is_available() else 1)" 2>/dev/null; then
    echo -e "${GREEN} MPS (Metal) backend available${NC}"
else
    echo -e "${YELLOW}⚠ MPS not available, will use CPU (slower)${NC}"
fi

# Summary
echo -e "${GREEN}=== Starting Background Training ===${NC}"
echo "Data:        $DATA_PATH"
echo "Run Dir:     $RUN_DIR"
echo "Python:      $(command -v python3)"
echo "Extra Args:  $EXTRA_ARGS"
echo ""

# Auto-resume if checkpoint exists
if [[ ! "$EXTRA_ARGS" =~ "--resume" ]] && [[ -f "$RUN_DIR/last.pt" ]]; then
    echo -e "${BLUE}Found existing checkpoint, will auto-resume from last.pt${NC}"
    EXTRA_ARGS="--auto-resume $EXTRA_ARGS"
fi

# Always enable notifications for background training
if [[ ! "$EXTRA_ARGS" =~ "--notify" ]]; then
    EXTRA_ARGS="--notify $EXTRA_ARGS"
fi

# Build command
TRAIN_CMD="python3 training/core/train.py --data \"$DATA_PATH\" --run-dir \"$RUN_DIR\" $EXTRA_ARGS"

# Show command
echo -e "${BLUE}Command:${NC}"
echo "  $TRAIN_CMD"
echo ""

# Record start time
date '+%Y-%m-%d %H:%M:%S' > "$START_TIME_FILE"

# Launch in background with nohup
echo -e "${YELLOW}Launching training process...${NC}"
nohup bash -c "$TRAIN_CMD" > "$TRAINING_LOG" 2>&1 &
TRAIN_PID=$!

# Save PID
echo "$TRAIN_PID" > "$PID_FILE"

# Wait a moment to check if process started successfully
sleep 2

if ps -p "$TRAIN_PID" > /dev/null 2>&1; then
    echo -e "${GREEN} Training started successfully!${NC}"
    echo ""
    echo "PID:         $TRAIN_PID"
    echo "Log:         $TRAINING_LOG"
    echo "Progress:    $RUN_DIR/progress.log"
    echo "Metrics:     $RUN_DIR/metrics.csv"
    echo ""
    echo -e "${BLUE}Monitor with:${NC}"
    echo "  tail -f $TRAINING_LOG"
    echo ""
    echo -e "${BLUE}Stop with:${NC}"
    echo "  kill $TRAIN_PID  # Graceful (saves checkpoint)"
    echo ""
    
    # Show initial output
    echo -e "${BLUE}Initial output:${NC}"
    sleep 1
    head -n 20 "$TRAINING_LOG" 2>/dev/null || echo "(log not ready yet)"
    
    echo ""
    echo -e "${GREEN}Training is running in background.${NC}"
    echo "Process will continue even if you close this terminal."
else
    echo -e "${RED}✗ Training process failed to start${NC}" >&2
    echo "Check log for errors: cat $TRAINING_LOG"
    rm -f "$PID_FILE"
    exit 1
fi
