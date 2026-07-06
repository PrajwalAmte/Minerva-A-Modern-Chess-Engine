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

### System Overview

```mermaid
graph TB
    GUI[Chess GUI<br/>Arena, Cute Chess, etc.]
    UCI[UCI Protocol]
    Engine[Minerva Engine]
    Search[Search Engine]
    Eval[Evaluation]
    MoveGen[Move Generation]
    
    GUI <-->|UCI Commands| UCI
    UCI --> Engine
    Engine --> Search
    Search --> MoveGen
    Search --> Eval
    
    style Engine fill:#f5ffe1
    style Search fill:#ffe1f5
    style Eval fill:#e1f5ff
```

### Search Architecture

```mermaid
graph TB
    Search[Alpha-Beta Search<br/>Iterative Deepening]
    TT[Transposition Table<br/>16-byte Entry]
    MoveGen[Move Generator]
    MoveOrder[Move Ordering]
    Pruning[Pruning & Reductions]
    QSearch[Quiescence Search]
    Eval[Evaluation]
    
    Search --> TT
    Search --> MoveGen
    Search --> MoveOrder
    Search --> Pruning
    Search --> QSearch
    QSearch --> Eval
    
    MoveOrder --> Killers[Killer Moves]
    MoveOrder --> History[History Heuristic]
    MoveOrder --> Counter[Countermove Table]
    MoveOrder --> SEE[Static Exchange Eval]
    
    Pruning --> Aspiration[Aspiration Windows]
    Pruning --> LMR[Late Move Reductions]
    Pruning --> NMP[Null Move Pruning]
    
    style Search fill:#ffe1f5
    style TT fill:#e1f5ff
    style Eval fill:#e1f5ff
```

### Evaluation System

```mermaid
graph LR
    Position[Board Position]
    Eval[Evaluator]
    Classical[Classical<br/>Material, PST<br/>Mobility, Safety]
    NNUE[NNUE<br/>HalfKP Net<br/>40960→512→32→1]
    Weights[weights_v0.bin<br/>MNUE Format]
    Score[Centipawn Score]
    
    Position --> Eval
    Eval --> Classical
    Eval --> NNUE
    Weights -.loaded by.-> NNUE
    Classical --> Score
    NNUE --> Score
    
    style NNUE fill:#e1f5ff
    style Classical fill:#f5ffe1
```

### Training Pipeline

```mermaid
graph TB
    PGN[Lichess PGN<br/>≥2200 Elo Games]
    Extract[extract.py<br/>Filter & Parse]
    Dataset[Binary Dataset<br/>MDTA Format]
    Features[features.py<br/>HalfKP Encoding]
    FeatureFile[Feature File<br/>MFTS Format]
    Train[train.py<br/>PyTorch + WDL Loss]
    Model[Trained Model<br/>float32 weights]
    Quantize[quantize.py<br/>→ int16/int8]
    Weights[weights_v0.bin<br/>MNUE Format]
    Verify[verify.py<br/>C++ vs Python]
    Engine[Minerva Engine]
    
    PGN --> Extract
    Extract --> Dataset
    Dataset --> Features
    Features --> FeatureFile
    FeatureFile --> Train
    Train --> Model
    Model --> Quantize
    Quantize --> Weights
    Weights --> Verify
    Verify --> Engine
    
    style Train fill:#ffe1f5
    style Weights fill:#e1f5ff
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

# Train the network (M1-optimized, saves everything to external SSD)
python train.py \
  --data "/Volumes/Extreme SSD/minerva-data/features_2200.bin" \
  --run-dir "/Volumes/Extreme SSD/minerva-data/runs/v1" \
  --epochs 50 --notify

# Quantize and verify
python quantize.py \
  --checkpoint "/Volumes/Extreme SSD/minerva-data/runs/v1/best.pt" \
  --output "/Volumes/Extreme SSD/minerva-data/weights_v1.bin"
python verify.py \
  --bin "/Volumes/Extreme SSD/minerva-data/weights_v1.bin" \
  --checkpoint "/Volumes/Extreme SSD/minerva-data/runs/v1/best.pt" \
  --engine ../build/explain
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
- **Chess Programming** — chessprogramming.org knowledge base and algorithm references
- **Lichess** — Open PGN database for training data
- **python-chess** — PGN parsing and position manipulation
- **PyTorch** — Neural network training framework