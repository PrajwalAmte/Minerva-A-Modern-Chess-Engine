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
//
// BMI2/PEXT optimization: On x86-64 CPUs with BMI2, uses PEXT instruction
// for direct index computation, eliminating the multiply-shift step.

namespace Magics {

void init();  // precomputes all tables; also calls Attacks::init()

extern bool has_pext;  // runtime BMI2 detection flag

} // namespace Magics
