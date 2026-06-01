#pragma once

#include "core/types.h"
#include <cstdint>

// Zobrist hash keys
//
// Initialized once via Zobrist::init() at engine startup.
// Never call init() more than once.
//
// Hash update protocol:
//   - XOR in the key when a piece appears on a square
//   - XOR in the same key when that piece leaves (XOR is its own inverse)
//   - XOR in castling / ep / side keys when those states change

namespace Zobrist {

// 12 piece types × 64 squares
extern uint64_t piece[12][64];

// 16 castling right combinations (bits: WK WQ BK BQ)
extern uint64_t castling[16];

// 8 en-passant files (0–7), 0 when no ep square
extern uint64_t en_passant[8];

// XOR in when it is Black's turn to move
extern uint64_t side;

void init();

} // namespace Zobrist
