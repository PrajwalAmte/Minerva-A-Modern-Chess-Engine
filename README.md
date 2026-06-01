# Minerva — A Modern Chess Engine

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey.svg)]()

A UCI-compliant chess engine built in C++20 with NNUE (Efficiently Updatable Neural Network) evaluation, featuring a complete Python training pipeline.

## Features

- **Full UCI Protocol** — Compatible with all major chess GUIs (Arena, Cute Chess, etc.)
- **Advanced Search** — Alpha-beta with iterative deepening, aspiration windows, transposition table, null move pruning, late move reductions, quiescence search
- **Hybrid Evaluation** — Classical evaluation + HalfKP NNUE with runtime weight loading
- **Training Pipeline** — End-to-end Python stack for data extraction, feature engineering, training, quantization, and verification
- **Bitboard Move Generation** — Magic bitboards with perft-validated correctness
- **Modern C++20** — Clean, type-safe codebase with comprehensive test coverage

## Architecture

```mermaid
graph TB
    subgraph "Engine Core (C++20)"
        UCI[UCI Protocol Handler]
        Search[Search Controller]
        MoveGen[Move Generator]
        Eval[Evaluation]
        TT[Transposition Table]
        Board[Board Representation]
        
        UCI --> Search
        Search --> TT
        Search --> MoveGen
        Search --> Eval
        MoveGen --> Board
        Eval --> Board
    end
    
    subgraph "Evaluation System"
        Classical[Classical Eval<br/>Material, PST, Mobility,<br/>King Safety, etc.]
        NNUE[NNUE Evaluator<br/>HalfKP Architecture<br/>40960→512→32→1]
        Weights[Weight File<br/>MNUE Binary Format]
        
        Eval --> Classical
        Eval --> NNUE
        NNUE -.loads.-> Weights
    end
    
    subgraph "Training Pipeline (Python)"
        Extract[Data Extraction<br/>Lichess PGN → Binary]
        Features[Feature Engineering<br/>FEN → HalfKP Indices]
        Train[Training Loop<br/>PyTorch + WDL Loss]
        Quantize[Quantization<br/>float32 → int16/int8]
        Verify[Verification<br/>C++ vs Python]
        
        Extract --> Features
        Features --> Train
        Train --> Quantize
        Quantize --> Verify
        Verify -.produces.-> Weights
    end
    
    subgraph "Move Generation"
        MoveGen --> Attacks[Attack Tables<br/>Pawn, Knight, King]
        MoveGen --> Magic[Magic Bitboards<br/>Rook, Bishop, Queen]
        MoveGen --> Legal[Legal Move Filter]
    end
    
    subgraph "Search Enhancements"
        Search --> Killers[Killer Moves]
        Search --> History[History Heuristic]
        Search --> Counter[Countermove Table]
        Search --> SEE[Static Exchange Eval]
        Search --> Aspiration[Aspiration Windows]
        Search --> LMR[Late Move Reductions]
        Search --> NMP[Null Move Pruning]
        Search --> QSearch[Quiescence Search]
    end
    
    style NNUE fill:#e1f5ff
    style Train fill:#ffe1f5
    style Search fill:#f5ffe1
```

## Quick Start

### Prerequisites

- **C++20 Compiler** — Clang 14+, GCC 11+, or MSVC 2019+
- **CMake** 3.20+
- **Python 3.10+** (for training pipeline)

### Building the Engine

```bash
# Clone the repository
git clone https://github.com/PrajwalAmte/Minerva-A-Modern-Chess-Engine.git
cd Minerva-A-Modern-Chess-Engine/minerva

# Build with CMake
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j

# Run the engine
./build/minerva
```

### Using the Engine

#### Command Line

```bash
# Interactive UCI mode
./build/minerva

# Analyze a position
echo "position fen r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4
go depth 12" | ./build/minerva

# Evaluation breakdown for any position
./build/explain "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
```

#### With Chess GUI

1. Open your chess GUI (Arena, Cute Chess, etc.)
2. Add `minerva` as a UCI engine
3. Configure time controls and play

### Training Your Own NNUE Network

```bash
# Setup Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r training/requirements.txt

# Run the full pipeline (requires Lichess PGN database)
cd training
bash run_pipeline.sh

# Train the network
python train.py --data features_1800.bin --run-dir runs/v0 --epochs 10

# Quantize and verify
python quantize.py --checkpoint runs/v0/weights_v0_f32.pt --output weights_v0.bin
python verify.py --bin weights_v0.bin --checkpoint runs/v0/weights_v0_f32.pt --engine ../build/explain
```

## Project Structure

```
minerva/
├── board/           # Board representation, FEN parsing
├── core/            # Bitboards, Zobrist hashing, types
├── eval/            # Classical + NNUE evaluation
├── movegen/         # Attack tables, magic bitboards, move generation
├── nnue/            # NNUE inference (C++)
├── search/          # Alpha-beta search, transposition table
├── uci/             # UCI protocol implementation
├── tools/           # Utilities (perft, explain)
├── tests/           # Unit tests (Catch2)
└── training/        # Python training pipeline
    ├── extract.py       # PGN → binary dataset
    ├── features.py      # FEN → HalfKP features
    ├── model.py         # PyTorch NNUE model
    ├── train.py         # Training loop
    ├── quantize.py      # Float32 → int16/int8
    ├── verify.py        # C++/Python verification
    ├── selfplay.sh      # Self-play generation
    └── rescore.py       # Stockfish rescoring
```

## Development Status

| Phase | Status | Description |
|-------|--------|-------------|
| Phase 1 | Complete | Board representation, move generation, perft validation |
| Phase 2 | Complete | Basic alpha-beta search, UCI protocol |
| Phase 3 | Complete | Advanced search (TT, killers, LMR, NMP, aspiration) |
| Phase 4 | Complete | Classical evaluation (8 components) |
| Phase 5 | Complete | NNUE integration with runtime weight loading |
| Phase 6a | Complete | Data collection pipeline |
| Phase 6b | Complete | Feature extraction (HalfKP) |
| Phase 6c | Complete | Training loop (PyTorch + WDL loss) |
| Phase 6d | Complete | Quantization & export (MNUE format) |
| Phase 6e | Complete | Iterative bootstrap (self-play) |
| Phase 7 |  Planned | Performance optimization (AVX2, BMI2, Lazy SMP) |
| Phase 8 |  Planned | Personality system (SPSA tuning) |
| Phase 9 |  Planned | Hardening & release |

## Performance Benchmarks

**Platform:** Apple M-series ARM64, single thread, Release build (`-O3 -march=native -flto`)

| Depth | Nodes | Time (ms) | NPS |
|-------|-------|-----------|-----|
| 10 | 19,204 | 21 | ~914k |
| 12 | 42,251 | 43 | ~983k |
| 14 | 160,064 | 163 | ~982k |

**Perft Results:**

| Position | Depth | Expected | Result |
|----------|-------|----------|--------|
| Startpos | 6 | 119,060,324 | Exact |
| Kiwipete | 5 | 193,690,690 | Exact |
| Position 3 | 5 | 674,624 | Exact |
| Position 4 | 5 | 15,833,292 | Exact |

## Testing

```bash
# Run all unit tests
./build/minerva_tests

# Run perft validation suite
./build/perft

# Evaluation breakdown for a position
./build/explain [--nnue weights.bin] [FEN]
```

**Test Coverage:** 163,945 assertions across 48 test cases (all passing)

## NNUE Architecture

```
Input:  40,960 sparse HalfKP features (king × piece × square)
L1:     512 neurons × 2 perspectives (White/Black)
        Activation: ClippedReLU [0, 127]
L2:     32 neurons
        Activation: ClippedReLU [0, 127]
L3:     1 output neuron (centipawns)

Total Parameters: 21,005,377
Quantization: int16 (L1), int8 (L2, L3)
Binary Format: MNUE v1 with FNV-1a architecture hash
```

## UCI Options

```
option name Hash type spin default 64 min 1 max 65536
option name NNUEFile type string default <empty>
```

## Documentation

- **[CODEBASE.md](CODEBASE.md)** — Code structure and module responsibilities
- **[LEARNING.md](LEARNING.md)** — Lessons learned and best practices

## Contributing

Contributions are welcome! Areas of interest:
- Performance optimizations (AVX2, BMI2, Lazy SMP)
- Opening book integration
- Endgame tablebase support
- Additional search heuristics (singular extensions, multi-cut, etc.)
- Extended personality profiles

## License

MIT License — see [LICENSE](LICENSE) file for details.

## Acknowledgments

- **Stockfish** — Reference implementation and search techniques
- **Lichess** — Open PGN database for training data
- **python-chess** — PGN parsing and position manipulation
- **PyTorch** — Neural network training framework