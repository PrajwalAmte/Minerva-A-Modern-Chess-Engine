#!/bin/bash
# scripts/monitor_training.sh — Monitor Training Progress
#
# Real-time monitoring dashboard for background training.
#
# Usage:
#   ./scripts/monitor_training.sh runs/m1_v1
#   ./scripts/monitor_training.sh runs/m1_v1 --watch

set -euo pipefail

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

# Check arguments
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <run-dir> [--watch]"
    echo ""
    echo "Examples:"
    echo "  $0 runs/m1_v1           # Show current status"
    echo "  $0 runs/m1_v1 --watch   # Auto-refresh every 10 seconds"
    exit 1
fi

RUN_DIR="$1"
WATCH_MODE=false

if [[ $# -gt 1 ]] && [[ "$2" == "--watch" ]]; then
    WATCH_MODE=true
fi

# Validate run directory
if [[ ! -d "$RUN_DIR" ]]; then
    echo -e "${RED}Error: Run directory not found: $RUN_DIR${NC}" >&2
    exit 1
fi

# Function to display status
show_status() {
    clear
    echo -e "${BOLD}${BLUE}=== Minerva Training Monitor ===${NC}"
    echo -e "${BLUE}Run Directory: ${RUN_DIR}${NC}"
    echo ""
    
    # Check if running
    PID_FILE="$RUN_DIR/train.pid"
    if [[ -f "$PID_FILE" ]]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            echo -e "${GREEN} Status: RUNNING (PID: $PID)${NC}"
            
            # Process info
            PCPU=$(ps -p "$PID" -o %cpu= | tr -d ' ')
            PMEM=$(ps -p "$PID" -o %mem= | tr -d ' ')
            ELAPSED=$(ps -p "$PID" -o etime= | tr -d ' ')
            echo "  CPU: ${PCPU}% | Memory: ${PMEM}% | Elapsed: ${ELAPSED}"
        else
            echo -e "${YELLOW}⚠ Status: STOPPED (stale PID: $PID)${NC}"
        fi
    else
        echo -e "${YELLOW}Status: NOT RUNNING (no PID file)${NC}"
    fi
    echo ""
    
    # Start time
    if [[ -f "$RUN_DIR/start_time.txt" ]]; then
        START_TIME=$(cat "$RUN_DIR/start_time.txt")
        echo -e "${CYAN}Started: ${START_TIME}${NC}"
        echo ""
    fi
    
    # Metrics
    METRICS_FILE="$RUN_DIR/metrics.csv"
    if [[ -f "$METRICS_FILE" ]]; then
        echo -e "${BOLD}${CYAN}=== Training Metrics ===${NC}"
        
        # Count epochs
        N_EPOCHS=$(($(wc -l < "$METRICS_FILE") - 1))
        if [[ $N_EPOCHS -gt 0 ]]; then
            echo "Completed Epochs: $N_EPOCHS"
            echo ""
            
            # Latest metrics
            LAST_LINE=$(tail -n 1 "$METRICS_FILE")
            EPOCH=$(echo "$LAST_LINE" | cut -d',' -f1)
            TRAIN_LOSS=$(echo "$LAST_LINE" | cut -d',' -f2)
            VAL_LOSS=$(echo "$LAST_LINE" | cut -d',' -f3)
            LR=$(echo "$LAST_LINE" | cut -d',' -f4)
            EPOCH_TIME=$(echo "$LAST_LINE" | cut -d',' -f5)
            TIMESTAMP=$(echo "$LAST_LINE" | cut -d',' -f6)
            
            echo "Latest Epoch: $EPOCH"
            echo "  Train Loss: $TRAIN_LOSS"
            echo "  Val Loss:   $VAL_LOSS"
            echo "  LR:         $LR"
            echo "  Epoch Time: ${EPOCH_TIME}s ($(echo "scale=2; $EPOCH_TIME/60" | bc)m)"
            echo "  Timestamp:  $TIMESTAMP"
            echo ""
            
            # Best validation loss
            BEST_VAL=$(tail -n +2 "$METRICS_FILE" | cut -d',' -f3 | sort -g | head -n 1)
            echo -e "${GREEN}Best Val Loss: $BEST_VAL${NC}"
            echo ""
            
            # Last 5 epochs summary
            echo -e "${CYAN}Recent History:${NC}"
            echo "  Epoch | Train Loss | Val Loss   | LR"
            echo "  ------|------------|------------|----------"
            tail -n 5 "$METRICS_FILE" | while IFS=',' read -r ep tr va lr rest; do
                if [[ "$ep" != "epoch" ]]; then
                    printf "  %-5s | %-10s | %-10s | %s\n" "$ep" "$tr" "$va" "$lr"
                fi
            done
            echo ""
        else
            echo "No completed epochs yet."
            echo ""
        fi
    else
        echo -e "${YELLOW}No metrics file found yet.${NC}"
        echo ""
    fi
    
    # Checkpoints
    echo -e "${BOLD}${CYAN}=== Checkpoints ===${NC}"
    for ckpt in best.pt last.pt final.pt; do
        CKPT_PATH="$RUN_DIR/$ckpt"
        if [[ -f "$CKPT_PATH" ]]; then
            SIZE=$(du -h "$CKPT_PATH" | cut -f1)
            MTIME=$(stat -f "%Sm" -t "%Y-%m-%d %H:%M:%S" "$CKPT_PATH" 2>/dev/null || stat -c "%y" "$CKPT_PATH" 2>/dev/null | cut -d'.' -f1)
            echo "  $ckpt: ${SIZE} (modified: ${MTIME})"
        fi
    done
    echo ""
    
    # Recent progress log
    PROGRESS_LOG="$RUN_DIR/progress.log"
    if [[ -f "$PROGRESS_LOG" ]]; then
        echo -e "${BOLD}${CYAN}=== Recent Activity ===${NC}"
        tail -n 15 "$PROGRESS_LOG"
        echo ""
    fi
    
    # Watch mode footer
    if [[ "$WATCH_MODE" == true ]]; then
        echo -e "${YELLOW}Watching... (updates every 10s, Ctrl+C to exit)${NC}"
    fi
}

# Main loop
if [[ "$WATCH_MODE" == true ]]; then
    while true; do
        show_status
        sleep 10
    done
else
    show_status
fi
