# Minerva Codebase Guide

A file-by-file walkthrough of every source file in the engine: what it does, the key logic inside it, and how it connects to everything else.

---

## Directory Map

```
minerva/
├── core/           Primitive types and data structures
├── board/          Board state, move application, FEN I/O
├── movegen/        Move generation, attack tables, magic bitboards
├── uci/            UCI protocol loop (Phase 1 stub)
├── tools/          Developer utilities (perft harness)
├── tests/          Catch2 unit + perft tests
├── eval/           (Phase 2 — evaluation, not yet implemented)
├── search/         (Phase 2 — alpha-beta search, not yet implemented)
└── nnue/           (Phase 3 — neural evaluation, not yet implemented)
```

---

## `core/types.h`

**The single source of truth for all fundamental types.**

Everything else includes this file. It defines:

### Enums

| Type | Values | Purpose |
|---|---|---|
| `Square` | A1…H8, SQ_NONE=64 | Integer 0–63; file = sq & 7, rank = sq >> 3 |
| `File` | FILE_A…FILE_H | 0–7 |
| `Rank` | RANK_1…RANK_8 | 0–7 |
| `Color` | WHITE=0, BLACK=1 | Used as array indices |
| `PieceType` | PAWN…KING (0–5) | Piece without color |
| `Piece` | W_PAWN…B_KING (0–11), NO_PIECE=12 | `piece = color * 6 + piece_type` |
| `MoveFlag` | See below | 4-bit flag field inside a Move |

### `MoveFlag` Encoding

Moves are 16 bits of logical content packed into a `uint32_t`. The upper 4 bits are the flag:

```
0x0  quiet move
0x1  double pawn push
0x2  king-side castle
0x3  queen-side castle
0x4  capture
0x5  en passant capture
0x8  knight promotion (quiet)
0x9  bishop promotion (quiet)
0xA  rook promotion (quiet)
0xB  queen promotion (quiet)
0xC  knight capture-promotion
0xD  bishop capture-promotion
0xE  rook capture-promotion
0xF  queen capture-promotion
```

The design is deliberately clean: `is_capture` = flag is 0x4 or ≥ 0xC. `is_promotion` = flag ≥ 0x8. The lower 2 bits of the promotion flags (0–3) encode the promoted piece type (N/B/R/Q).

### `struct Move`

32-bit packed move:
- Bits 0–5: `from` square
- Bits 6–11: `to` square
- Bits 12–15: flag

Key methods: `from()`, `to()`, `flags()`, `is_capture()`, `is_promotion()`, `is_castle()`, `is_en_passant()`, `promotion_piece()`.

`Move::make(from, to, flag)` is the factory function used everywhere.

### Helper Functions

`make_square(file, rank)`, `file_of(sq)`, `rank_of(sq)`, `flip(color)`, `make_piece(color, ptype)`, `color_of(piece)`, `type_of(piece)`, `relative_rank(color, rank)`.

`PIECE_VALUE[7]` holds centipawn values for classical evaluation: pawn=100, knight=320, bishop=330, rook=500, queen=900, king=20000.

---

## `core/bitboard.h` + `core/bitboard.cpp`

**64-bit integer board representation and bit manipulation primitives.**

### What is a Bitboard?

A `Bitboard` is a `uint64_t` where each bit represents one square of the board (bit 0 = A1, bit 63 = H8). You can represent "all White pawns" as a single integer and operate on all of them simultaneously with bitwise AND/OR/shift — no loops needed.

### Constants

Pre-masked ranks and files: `BB_RANK_1`, `BB_RANK_2`, `BB_RANK_7`, `BB_RANK_8`, `BB_FILE_A`, `BB_FILE_H`, etc. Used as masks when shifting to prevent wrap-around.

### Bit Primitives (`bitboard.h`)

| Function | What it does |
|---|---|
| `popcount(b)` | Count set bits — wraps `std::popcount` (C++20) |
| `lsb(b)` | Index of lowest set bit — wraps `std::countr_zero` |
| `msb(b)` | Index of highest set bit |
| `pop_lsb(b)` | Extract and clear the lowest set bit; returns its square |

These are the core of every move generation loop: `for (Bitboard b = pieces; b; ) { Square s = pop_lsb(b); ... }`.

### Direction Shifts

`shift_n`, `shift_s`, `shift_e`, `shift_w`, `shift_ne`, `shift_nw`, `shift_se`, `shift_sw` — each shifts the bitboard one step in a compass direction, masking out file A or H to stop wrap-around.

### Pawn Helpers

`pawn_push(color, pawns)` — shifts north for White, south for Black.  
`pawn_attacks_left`, `pawn_attacks_right`, `pawn_attacks` — diagonal attack sets for a color.

### `bitboard.cpp`

Only contains `bb_to_string()` and `bb_print()` — ASCII grid visualisation of a bitboard for debugging.

---

## `core/zobrist.h` + `core/zobrist.cpp`

**Zobrist hashing: a cheap, incremental 64-bit position fingerprint.**

### Why Zobrist?

The transposition table (Phase 2) needs to look up positions quickly. Recomputing a hash from scratch each time is slow. Zobrist hashing lets you maintain the hash incrementally: when a piece moves, XOR out its old key (piece × from-square) and XOR in its new key (piece × to-square). XOR is its own inverse, so undo is free.

### Key Tables

| Table | Size | Purpose |
|---|---|---|
| `piece[12][64]` | 768 keys | One key per (piece, square) combination |
| `castling[16]` | 16 keys | One key per castling-rights bitmask (4 bits = 16 states) |
| `en_passant[8]` | 8 keys | One key per en-passant file |
| `side` | 1 key | XORed in whenever it is Black to move |

### `init()`

Fills all tables with random `uint64_t` values from a **fixed seed** (`0xDEADBEEFCAFEBABE`). The fixed seed ensures the hash values are identical across runs — critical for regression testing and transposition table reproducibility.

---

## `movegen/magic.h`

**The public interface to magic bitboard infrastructure.**

Declares `Magics::init()` and documents the lookup formula:

```
index  = (occupancy & mask) * magic >> shift
attack = entry.attacks[index]
```

Call `Magics::init()` once at startup. It precomputes all tables and calls `Attacks::init()` at the end.

---

## `movegen/magic.cpp`

**The heart of the move generator: runtime magic-finder + all attack tables.**

This is the most complex file in the engine.

### Problem Being Solved

Sliding pieces (bishop, rook, queen) can be blocked by other pieces. The set of squares a rook on D4 attacks depends on which squares between it and the board edge are occupied. There are up to 2^12 = 4096 different occupancy patterns for a rook. We need O(1) lookup.

### Magic Bitboard Technique

For each square, we:
1. Compute a **relevance mask** — the inner squares a slider can reach (edges excluded because a piece on the edge is always a blocker regardless).
2. Find a **magic number** — a 64-bit constant such that `(occupancy & mask) * magic >> shift` produces a unique index for every possible occupancy subset.
3. Store the precomputed attack set at that index.

Lookup is then: mask → multiply → shift → table index → attack bitboard. Three operations, no branching, O(1).

### `slow_slider` / `slow_rook` / `slow_bishop`

Reference ray-casters used only during precomputation. They trace rays in each direction, stopping when a blocker is hit. Correct but slow — used to generate the ground-truth attack sets that the magic table must match.

### `make_rook_mask` / `make_bishop_mask`

Build the relevant occupancy mask for each square. Excludes edges (rank 1, rank 8, file A, file H) because pieces on those squares always block regardless of occupancy — including them would waste bits and make the table bigger.

### `build_magic`

The runtime magic-finder for a single square. Uses **Carry-Rippler** subset enumeration to iterate over all `2^n` occupancy subsets of the mask (where n = popcount of mask). For each candidate magic:

1. Quick filter: the top 8 bits of `(mask * magic) >> 56` must have ≥6 set bits (rejects bad candidates fast).
2. Full collision test: hashes all subsets into the table, checking that no two different occupancy patterns with different attack sets land on the same index.

Typical startup time for all 128 squares (64 rook + 64 bishop): under 50ms.

### Pool Sizes

- `rook_table[102400]` — sum of 2^(popcount(mask)) over all 64 squares
- `bishop_table[5248]` — same for bishops

### `Attacks::init()`

After magics are built, initialises the non-slider tables with simple bitwise formulas:
- `pawn_attacks[color][sq]` — two diagonal bits
- `knight_attacks[sq]` — eight L-shaped offsets with file-wrap masking
- `king_attacks[sq]` — eight adjacent squares

### Exported Attack Functions

`Attacks::bishop_attacks(sq, occ)`, `Attacks::rook_attacks(sq, occ)`, `Attacks::queen_attacks(sq, occ)` — perform the magic lookup. Used everywhere in move generation and legality checking.

---

## `movegen/attacks.h`

**Declaration header for all attack tables.**

Declares the three precomputed arrays (`pawn_attacks`, `knight_attacks`, `king_attacks`) as `extern` globals defined in `magic.cpp`, and the three slider attack functions. Also defines `queen_attacks` inline as the union of bishop + rook attacks.

---

## `movegen/movegen.h`

**`MoveList` struct and the two public move generation functions.**

### `MoveList`

A fixed-capacity array of 256 `Move` values on the stack. Never allocates heap memory. Includes `push()`, `begin()`, `end()` for iteration, and a `size` counter.

256 is chosen because the maximum legal moves in any chess position is around 218. 256 gives a safe margin with no wasted space.

### Public API

```cpp
int generate_legal(const Position& pos, MoveList& list);
int generate_captures(const Position& pos, MoveList& list);
```

Both fill `list` and return the count. `generate_captures` is for quiescence search — only captures and promotions.

---

## `movegen/movegen.cpp`

**Pseudo-legal generation + legality filtering.**

### `is_legal(pos, move)`

Makes the move on a mutable copy of the position, checks if the (now-previous) side's king is in check, then undoes the move. Any move that leaves its own king in check is illegal. This is the simple, correct approach — fast enough for Phase 1.

### `push_moves`

Helper that iterates a destination bitboard and pushes one move per bit.

### `push_pawn_move`

Handles pawn move complexity: if the destination is the promotion rank, emits four moves (Q/R/B/N). Otherwise emits one. Also handles the capture/quiet flag distinction.

### `generate_pseudo`

Generates all pseudo-legal moves for the side to move. Called with `captures_only=false` for full generation or `true` for quiescence. Structure:

**Pawns:**
- Single push: shift forward one rank, mask to non-promotion squares
- Promotion via single push: shift forward, mask to rank 8/1
- Double push: from starting rank only, both intermediate and target must be empty
- Left/right captures: `pawn_attacks_left/right` masked to enemy pieces, with promotion handling
- En passant: `Attacks::pawn_attacks[them][ep_square]` intersected with own pawns

For captures the from-square is recovered from the to-square by reversing the shift direction:
- Left capture (nw for White = +7): `from = to - 7` (White) or `to + 9` (Black)  
- Right capture (ne for White = +9): `from = to - 9` (White) or `to + 7` (Black)

**Knights, Bishops, Rooks, Queens, King:** Standard attack-table lookup, masked to `~ours` (can't capture own pieces), further masked to `theirs` if captures-only.

**Castling:**
- Only generated when not in check
- Requires: castling-right bit set, transit squares empty, transit squares not attacked by opponent
- White: e1g1 (king-side), e1c1 (queen-side)
- Black: e8g8 (king-side), e8c8 (queen-side)

### `generate_legal` / `generate_captures`

Calls `generate_pseudo`, then filters in-place using `is_legal`. The filtering writes legal moves back over the front of the same array, avoiding a second `MoveList` on the stack.

---

## `movegen/attacks.cpp`

**Placeholder translation unit.**

The attack table data and all attack functions live in `magic.cpp`. This file exists so CMake can compile a `movegen` static library without linker issues. Contains only a comment explaining this.

---

## `board/position.h`

**Class declaration for the board state.**

### `CastlingRight` Enum

Four bits: `WK_SIDE=1`, `WQ_SIDE=2`, `BK_SIDE=4`, `BQ_SIDE=8`. Combined with bitwise OR; tested with bitwise AND.

### `StateInfo`

Holds everything that cannot be reconstructed from the piece positions alone:
- `hash` — current Zobrist hash
- `ep_square` — en passant target square (SQ_NONE if none)
- `castling_rights` — 4-bit bitmask
- `halfmove_clock` — half-moves since last capture or pawn move (50-move rule)
- `captured` — piece that was captured (for undo)
- `prev` — pointer to the previous `StateInfo` (forms a linked list for undo)

`StateInfo` objects are allocated by the caller (on the search stack), not by `Position`. This avoids heap allocation in the search loop.

### `Position` Data Members

```cpp
Bitboard bb_[6]       // one bitboard per piece type (all colors combined)
Bitboard occ_[2]      // total occupancy per color
Piece    board_[64]   // mailbox: piece on each square for O(1) lookup
Color    stm_         // side to move
StateInfo* si_        // pointer to current state
int fullmove_         // full-move counter
static const int castling_rights_mask_[64]  // per-square castling right masks
```

### Key Design: Three Redundant Structures

The position tracks the same information three ways:
- `bb_[pt]` — answers "which squares have a piece of type pt?" fast (for move generation)
- `occ_[c]` — answers "which squares have a piece of color c?" fast (for attack detection)
- `board_[sq]` — answers "what piece is on square s?" in O(1) (for make/undo)

All three are kept in sync by `put_piece`, `remove_piece`, `move_piece`.

---

## `board/position.cpp`

**Move application, board mutation, and attack detection.**

### `castling_rights_mask_[64]`

A lookup table indexed by square. When a piece moves from or to a square, AND the castling rights with this value. Only the 6 relevant squares are non-trivial:
- A1: clears WQ_SIDE
- E1: clears WK+WQ
- H1: clears WK_SIDE
- A8: clears BQ_SIDE
- E8: clears BK+BQ
- H8: clears BK_SIDE

All other squares use `ANY_CASTLING` (0xF = no change).

### `put_piece` / `remove_piece` / `move_piece`

Atomic operations that keep `bb_`, `occ_`, and `board_` in sync. Every board mutation goes through these — nothing ever writes `board_[sq]` directly.

### `attacked_by(sq, attacker)`

Tests whether a square is attacked by any piece of a given color. Uses the "reverse attack" trick: instead of finding all squares a White rook attacks, ask "does a rook on this square attack any White rook?" — same result, one lookup. Checks pawns, knights, king, bishops+queen (diagonal), rooks+queen (orthogonal) in order.

### `make_move`

Six steps:

1. **Inherit state** — copy `StateInfo` from previous; reset ep, captured.
2. **XOR out old hash components** — ep file key and castling key from the previous state.
3. **Handle captures** — en passant removes the captured pawn from a square one rank behind `to`; regular captures remove the piece on `to`.
4. **Move the piece** — three branches: castle (moves king + rook separately), promotion (removes pawn, places promoted piece), normal (move_piece).
5. **Update ep square** — if it was a double pawn push, set `ep_square` to the skipped square and XOR in its hash key.
6. **Update castling rights** — AND with `castling_rights_mask_[from] & castling_rights_mask_[to]`. XOR in new castling key.
7. **Flip side to move** — XOR in the side key.

### `undo_move`

Reverses `make_move` by working through the inverse operations:
- Flip side back
- Restore `si_` pointer to previous
- Undo piece movements in reverse order of `make_move`
- Restore captured pieces to their original squares

### `make_null_move` / `undo_null_move`

Used in null-move pruning (Phase 2). Passes the turn without moving any piece. Only updates the hash (flip side, clear ep key) and the `StateInfo` chain. Undo just restores the pointer and flips the side back.

### `to_string`

Prints an ASCII board diagram with file letters and rank numbers, followed by the FEN string.

---

## `board/fen.cpp`

**FEN parsing and generation.**

### FEN Format

FEN (Forsyth-Edwards Notation) encodes a complete chess position as a string:
```
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
│                                            │ │    │ │ └── fullmove number
│                                            │ │    │ └──── halfmove clock
│                                            │ │    └────── en passant square
│                                            │ └─────────── castling rights
│                                            └───────────── side to move
└────────────────────────────────────────────────────────── piece placement (rank 8 down to rank 1)
```

### `Position::set(fen, si)`

Parses the six FEN fields in order. Piece placement iterates characters: `/` means move down a rank, digits skip empty squares, piece letters call `put_piece`. The Zobrist hash is built incrementally during parsing so it's consistent with `make_move`'s incremental updates.

### `Position::to_fen()`

The inverse: rebuilds a FEN string from the board state. Writes piece characters rank by rank (8 down to 1), counting consecutive empty squares and writing the digit when a piece or end-of-rank is encountered.

### `Position::set_startpos(si)`

A convenience wrapper: `set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", si)`.

---

## `uci/uci.cpp`

**Universal Chess Interface protocol loop.**

UCI is the standard protocol engines use to communicate with GUIs and testing tools. The engine reads commands from stdin and writes responses to stdout.

### Commands Implemented

| Command | Response |
|---|---|
| `uci` | Prints name, author, `uciok` |
| `isready` | Prints `readyok` |
| `ucinewgame` | Resets to startpos |
| `position startpos [moves ...]` | Loads startpos, applies move list |
| `position fen <fen> [moves ...]` | Loads FEN, applies move list |
| `go` | Returns `bestmove` (first legal move — Phase 1 stub) |
| `d` | Prints ASCII board diagram |
| `quit` | Exits |

### Move Parsing

UCI move strings are in the form `e2e4` or `e7e8q` (promotion). The parser:
1. Decodes from/to squares from the characters
2. Looks at the board to determine the flag: king moving 2 squares → castle, pawn to ep square → en passant, 5-character string → promotion, occupied destination → capture

### Phase 1 Stub

The `go` command currently returns the first legal move rather than searching. The search integration is Phase 2.

---

## `tools/perft.cpp`

**Performance test (perft) harness for move generator correctness.**

### What is Perft?

Perft counts the number of leaf nodes at a given depth from a position. The counts at each depth are known for standard positions and serve as definitive correctness tests for move generators. If `perft(startpos, 6) == 119,060,324`, the move generator is correct.

### `perft(pos, depth)`

Recursive function with bulk-counting at depth 1: at depth 1, it returns `list.size` without making each move. This matches the standard perft convention.

### `divide(pos, depth)`

Runs perft one level deeper per first move, printing `move: subtree_count` for each. Invaluable for isolating which moves are over- or under-counted when perft fails.

### `run_selftest()`

Runs `perft(startpos, d)` for d = 1..6 against hardcoded expected values and reports PASS/FAIL with timing.

### Modes

- `perft test` — runs the self-test
- `perft perft <fen> <depth>` — single perft count with timing
- `perft divide <fen> <depth>` — divide output

---

## `tests/`

**Catch2 v3 unit and integration tests.**

### `test_main.cpp`

Contains `CATCH_CONFIG_MAIN` (or equivalent) — the single Catch2 entry point. Compiled once; all other test files are linked against it.

### `test_bitboard.cpp`

Unit tests for `core/types.h` and `core/bitboard.h`:
- Square encoding/decoding (`make_square`, `file_of`, `rank_of`)
- Piece encoding/decoding (`make_piece`, `color_of`, `type_of`)
- Move encoding: from/to/flags, `is_capture`, `is_promotion`, `promotion_piece`
- `NULL_MOVE` sentinel
- `sq_bb`, `popcount`

### `test_fen.cpp`

Tests `Position::set()` and `Position::to_fen()`:
- FEN round-trips (parse then serialize must reproduce exact input string)
- Correct side to move, ep square, castling rights after parsing
- Piece placement on specific squares

### `test_perft.cpp`

Integration perft tests against four known positions:

| Position | FEN | Depth tested |
|---|---|---|
| Startpos | `rnbqkbnr/pppppppp/...` | 1–5 |
| Kiwipete | `r3k2r/p1ppqpb1/...` | 1–4 (exercises castling, EP, promotion) |
| CPW Position 3 | `8/2p5/3p4/KP5r/...` | 1–5 (pins, en passant) |
| CPW Position 5 | `rnbq1k1r/pp1Pbppp/...` | 1–3 (promotion + check) |

---

## `CMakeLists.txt`

**Build system configuration.**

### Build Types

| Type | Flags | Use |
|---|---|---|
| `Release` (default) | `-O3 -march=native -flto -DNDEBUG` | Normal development and benchmarking |
| `Debug` | `-O0 -g -fsanitize=address,undefined` | Bug hunting (note: ASAN is slow with the runtime magic-finder) |
| `Profile` | `-O3 -march=native -flto -fno-omit-frame-pointer` | Profiling with `perf` or Instruments |

### Static Library Layering

```
core  ←  movegen  ←  board
              ↑            ↑
         (attacks)     (fen, position)
```

Each layer links the one below. Executables link all three.

### Executables

| Binary | Purpose |
|---|---|
| `build/minerva` | UCI engine |
| `build/perft` | Perft correctness harness |
| `build/minerva_tests` | Catch2 test suite |

### Configuring a Build

```sh
# Release (default — used for running the engine)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(sysctl -n hw.ncpu)

# Debug (for bug investigation)
cmake -S . -B build_debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build_debug -j$(sysctl -n hw.ncpu)
```

---

## Data Flow Summary

```
FEN string
    │
    ▼
Position::set()          ← board/ (fen.cpp)
    │ fills bb_, occ_, board_, hash
    ▼
generate_legal()         ← movegen/ (movegen.cpp)
    │ calls generate_pseudo → attack tables (magic.cpp)
    │ filters via is_legal → attacked_by (position.cpp)
    ▼
MoveList
    │
    ▼
Position::make_move()    ← board/ (position.cpp)
    │ updates bb_, occ_, board_, hash, StateInfo
    ▼
(recursive search / perft)
    │
    ▼
Position::undo_move()    ← board/ (position.cpp)
    │ reverses all changes via StateInfo chain
    ▼
back to original state
```
