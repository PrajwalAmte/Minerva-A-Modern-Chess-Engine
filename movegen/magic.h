#pragma once

#include "core/types.h"
#include "core/bitboard.h"

// Magic bitboard infrastructure for sliding pieces (bishop, rook).
//
// Each square has a precomputed magic entry containing:
//   mask   — the relevant occupancy mask (inner squares only — no edges)
//   magic  — magic multiplier
//   shift  — 64 - number of relevant occupancy bits
//   attacks— pointer into a shared attack table pool
//
// Lookup:   index = (occupancy & mask) * magic >> shift
//           attack = entry.attacks[index]
//
// Call Magics::init() once at startup before any move generation.

namespace Magics {

void init();  // precomputes all tables; also calls Attacks::init()

} // namespace Magics
