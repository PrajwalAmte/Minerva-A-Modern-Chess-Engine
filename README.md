# Minerva — A Modern Chess Engine

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey.svg)]()

A UCI-compliant chess engine built in C++20 with NNUE (Efficiently Updatable Neural Network) evaluation, featuring a complete Python training pipeline.

## Features

- **Full UCI Protocol** — Compatible with all major chess GUIs (Arena, Cute Chess, etc.)
- **Advanced Search** — Alpha-beta with iterative deepening, aspiration windows, transposition table, null move pruning, late move reductions, quiescence search
- **Neural Evaluation** — HalfKP NNUE built into the program, with optional personalities and explanations
- **Training Pipeline** — End-to-end Python stack for self-play data generation, training, quantization, and verification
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
    NNUE[NNUE<br/>HalfKP Net<br/>40960→512→32→1]
    Terms[Positional facts<br/>pawns, mobility, king safety]
    Score[Centipawn Score]
    Why[Explanations]

    Position --> NNUE --> Score
    Position --> Terms
    Terms -.personality only.-> Score
    Terms --> Why
    NNUE --> Why

    style NNUE fill:#e1f5ff
    style Terms fill:#f5ffe1
```

### Training Pipeline

```mermaid
graph LR
    Datagen[datagen<br/>self-play positions] --> Merge[merge_shards.py]
    Merge --> Train[train.py<br/>PyTorch]
    Train --> Quantize[quantize.py<br/>int16 / int8]
    Quantize --> Verify[verify.py<br/>engine vs PyTorch]
    Verify --> SPRT[SPRT against<br/>current network]
```

## Quick Start

### Prerequisites

- **C++20 Compiler** — Clang 14+ or GCC 11+ (MSVC is not supported)
- **CMake** 3.20+
- **Python 3.10+** (for training pipeline)

### Building the Engine

```bash
# Clone the repository
git clone https://github.com/PrajwalAmte/Minerva-A-Modern-Chess-Engine.git
cd Minerva-A-Modern-Chess-Engine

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
# (the sleep keeps input open until the search finishes)
(echo "position fen r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
 echo "go depth 12"; sleep 5) | ./build/minerva

# Evaluation breakdown for any position
./build/explain "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
```

#### With Chess GUI

1. Open your chess GUI (Arena, Cute Chess, etc.)
2. Add `minerva` as a UCI engine
3. Configure time controls and play

### Training Your Own NNUE Network

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r training/requirements.txt
cmake -S . -B build && cmake --build build -j

# self-play data -> training -> export -> verification (resumable, takes hours to days on an M1)
mkdir -p ~/minerva-data/bin && cp build/datagen build/explain ~/minerva-data/bin/
PY=$PWD/.venv/bin/python bash scripts/full_run.sh
```

The built-in network generates the data for the next one. To use a new network,
replace `nnue/minerva.nnue` and rebuild, or try it first with the `NNUEFile` option.

## Project Structure

```
.
├── board/           # Board representation, FEN parsing
├── core/            # Bitboards, Zobrist hashing, types
├── eval/            # Network score, positional terms, personalities
├── movegen/         # Attack tables, magic bitboards, move generation
├── nnue/            # NNUE inference and the built-in network
├── search/          # Alpha-beta search, transposition table, personalities
├── uci/             # UCI protocol
├── third_party/     # Fathom (tablebase probing, MIT)
├── tools/           # perft, explain, datagen
├── tests/           # Unit tests (Catch2)
├── scripts/         # training, SPRT, feature ablation, SPSA tuning
└── training/
    ├── core/        # model.py, dataset.py, train.py
    └── utils/       # merge_shards.py, quantize.py, verify.py
```

## Current State

| Area | State |
|------|-------|
| Search | Alpha-beta/PVS, TT (2-bucket), NMP, LMR, razoring, reverse futility, LMP, SEE pruning, singular extensions, ProbCut, IID, aspiration windows. Each has a UCI toggle for ablation testing. |
| Evaluation | Neural network only. Positional terms feed explanations and personalities, not the default score. |
| NNUE | HalfKP 40960→512→32→1, incremental accumulators, NEON `sdot` on arm64 with a portable fallback. Built into the program; `NNUEFile` loads another. |
| Network strength | Trained on 30M self-play positions, it beat the hand-written evaluation it replaced: +48 ± 23 Elo at 8+0.08 (756 games, SPRT passed) and +12 ± 23 at 5+0.05 (600 games). A second network (mirror augmentation, weight decay, matched schedule; validation loss 0.00764) then beat that one by +80 ± 23 at 8+0.08 (600 games) and is the built-in one. |
| Rating | Against Stockfish 19 with its strength limit (`UCI_Elo`), 8+0.08, one thread each, 300 games per level: +40 ± 33 against the 2400 setting, −70 ± 36 against 2600 and −215 ± 40 against 2800. That puts Minerva at about **2500** on that scale. Stockfish's limited levels are only an approximation of rating lists, so treat it as a rough guide, not a rating. |
| Personalities | `Aggressive` / `Positional` / `Defensive` lean the score towards certain positional terms and change some search parameters. Against Default (600 games each): Aggressive -12 ± 20 Elo, Positional -23 ± 20, Defensive -35 ± 21. |
| Extras | `MultiPV`, `Skill` (human-like move choice), `ExplainMove`, `Contempt`. |
| Lazy SMP | Threads share a lockless transposition table (`key ^ data` check on atomic words). |
| Opening book | Polyglot `.bin` books: set `BookFile` and `OwnBook`. No book is shipped. |
| Tablebases | Syzygy via [Fathom](https://github.com/jdart1/Fathom): set `SyzygyPath` to a folder of `.rtbw` / `.rtbz` files. |

## Testing

```bash
cmake -S . -B build && cmake --build build -j
./build/minerva_tests                      # unit tests
./build/minerva bench 10                   # node-count signature
./build/minerva bench 10 other.nnue        # same with another network
bash scripts/sprt.sh NEW BASE openings.epd # SPRT via fastchess / cutechess-cli
OPENINGS=openings.epd bash scripts/ablate.sh build/minerva    # worth of each search technique
python3 scripts/spsa.py --engine build/minerva --openings openings.epd   # tune search constants
```

`bench` is deterministic: a speed-only change must leave the node count identical.
A change to search or evaluation should be validated with an SPRT, not by intuition.

## Performance Benchmarks

**Platform:** Apple M-series ARM64, single thread, Release build (`-O3 -march=native -flto`), `bench 10`

| Nodes | NPS |
|-------|-----|
| 1,021,973 | ~0.6M |

## Documentation

- **[LEARNING.md](LEARNING.md)** — Lessons learned and best practices

## Contributing

Contributions are welcome! Areas of interest:
- Performance optimizations (AVX2, BMI2, search scaling across threads)
- A stronger network (better training data)
- SPSA tuning and ablation SPRTs of each search technique
- Extended personality profiles

## License

MIT License — see [LICENSE](LICENSE) file for details.

## Acknowledgments

- **Stockfish** — Reference implementation and search techniques
- **Chess Programming** — chessprogramming.org knowledge base and algorithm references
- **python-chess** — PGN parsing and position manipulation
- **PyTorch** — Neural network training framework