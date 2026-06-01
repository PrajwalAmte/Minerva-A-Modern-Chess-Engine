#pragma once

#include "board/position.h"
#include <cstdint>
#include <string>

// Network architecture constants.
// These MUST match the values used during training (they are embedded in the
// arch_hash field of the weight file so a mismatch is detected on load).
static constexpr int NNUE_FT_IN   = 40960;  // HalfKP features per perspective
static constexpr int NNUE_L1      = 512;    // Feature-transformer output neurons
static constexpr int NNUE_L2      = 32;     // First hidden layer width
static constexpr int NNUE_L2_SHIFT = 6;    // Right-shift applied after L2 accumulation
static constexpr int NNUE_SCALE   = 400;    // Divide L3 output by this → centipawns

// L1 accumulator for both perspectives.
// Phase 5: populated by nnue_refresh (from scratch) on every evaluation call.
// Phase 7: updated incrementally via make/undo delta application.
struct NNUEAccumulator {
    int16_t white[NNUE_L1];  // white-king perspective activations
    int16_t black[NNUE_L1];  // black-king perspective activations
};

// Load a weight file in Minerva's binary NNUE format.
// Returns true on success. Fails loudly if magic, version, or arch_hash
// does not match the compiled-in architecture constants.
bool nnue_load(const std::string& path);

// Release loaded weights and disable NNUE.
void nnue_free();

// Returns true when a valid weight file has been loaded.
bool nnue_loaded();

// Build the L1 accumulator from scratch for the current position.
// This is an O(pieces × L1) operation — used for lazy Phase 5 evaluation
// and for "refresh" when the king moves in the incremental Phase 7 path.
void nnue_refresh(const Position& pos, NNUEAccumulator& acc);

// Forward pass: L1 → (ClippedReLU) → L2 → (ClippedReLU) → L3.
// Returns centipawns from side-to-move's perspective.
// 'acc' must have been populated by nnue_refresh.
int nnue_forward(const NNUEAccumulator& acc, Color stm);

// Convenience: refresh + forward in one call.
// Used by Eval::evaluate when no incremental accumulator is available.
int nnue_evaluate(const Position& pos);
