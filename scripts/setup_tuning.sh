#!/bin/bash
# SPSA Tuning Setup Script for Minerva Chess Engine
# This script helps configure and run SPSA parameter tuning

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
ENGINE_PATH="$PROJECT_ROOT/build/minerva"
CONFIG_PATH="$PROJECT_ROOT/config/spsa_params.txt"

echo "=== Minerva SPSA Tuning Setup ==="
echo ""

# Check if engine is built
if [ ! -f "$ENGINE_PATH" ]; then
    echo "Error: Engine not found at $ENGINE_PATH"
    echo "Please build the engine first: cmake --build build --config Release"
    exit 1
fi

echo "Engine found: $ENGINE_PATH"

# Check for tuning tools
if command -v fastchess &> /dev/null; then
    TUNER="fastchess"
    echo "Using fastchess for tuning"
elif command -v cutechess-cli &> /dev/null; then
    TUNER="cutechess-cli"
    echo "Using cutechess-cli for tuning"
else
    echo ""
    echo "Error: Neither fastchess nor cutechess-cli found"
    echo ""
    echo "Please install one of:"
    echo "  - fastchess: https://github.com/Disservin/fast-chess"
    echo "  - cutechess-cli: https://github.com/cutechess/cutechess"
    echo ""
    exit 1
fi

echo ""
echo "=== SPSA Configuration ==="
echo "Parameter file: $CONFIG_PATH"
echo ""
echo "Recommended tuning setup:"
echo "  - Games: 50,000+ (200 games/iteration × 250+ iterations)"
echo "  - Time control: 1+0.01 (1 second + 10ms increment)"
echo "  - Concurrency: $(nproc) games (adjust based on CPU cores)"
echo "  - SPSA iterations: 250-500"
echo ""
echo "High-priority parameters (tune first):"
echo "  - lmr_base, lmr_divisor"
echo "  - null_move_base_R"
echo "  - aspiration_window_init"
echo "  - futility_margin_per_ply"
echo ""
echo "=== UCI Parameter Commands ==="
echo ""
echo "To manually test parameters, use UCI commands like:"
echo "  echo -e 'setoption name lmr_base value 80\\nposition startpos\\ngo depth 10' | $ENGINE_PATH"
echo ""
echo "=== Next Steps ==="
echo ""
echo "1. Review parameters in: $CONFIG_PATH"
echo "2. Set up $TUNER configuration file"
echo "3. Run tuning session (may take 24-48 hours for full tuning)"
echo "4. Apply best parameters to personality.cpp defaults"
echo ""
echo "Example fastchess SPSA command:"
echo "  fastchess -engine cmd=$ENGINE_PATH -each tc=1+0.01 -spsa file=$CONFIG_PATH -games 50000 -concurrency $(nproc)"
echo ""
echo "For detailed tuning guide, see: https://github.com/Disservin/fast-chess/wiki/SPSA"
echo ""
