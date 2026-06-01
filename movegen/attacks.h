#pragma once

#include "core/types.h"
#include "core/bitboard.h"

// Attack table declarations
//
// All tables are precomputed at startup via Attacks::init().
// Magic bitboard tables for sliders are precomputed in magic.cpp.

namespace Attacks {

// Non-slider precomputed tables
extern Bitboard pawn_attacks[2][64];   // [color][square]
extern Bitboard knight_attacks[64];
extern Bitboard king_attacks[64];

// Slider attacks using magic bitboards (defined in magic.cpp)
Bitboard bishop_attacks(Square sq, Bitboard occupancy);
Bitboard rook_attacks  (Square sq, Bitboard occupancy);

inline Bitboard queen_attacks(Square sq, Bitboard occupancy) {
    return bishop_attacks(sq, occupancy) | rook_attacks(sq, occupancy);
}

// Initialize all non-magic tables (call this from magic.cpp::init as well)
void init();

} // namespace Attacks
