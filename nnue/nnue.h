#pragma once

#include "board/position.h"
#include <cstdint>
#include <string>

#include "nnue/nnue_arch.h"

// A network is built into the binary and active from startup, so evaluation
// always works.  nnue_load replaces it with another file in Minerva's format;
// on failure (bad magic, arch_hash or size) the current network stays.
bool nnue_load(const std::string& path);

// Return to the built-in network.
void nnue_use_builtin();

// Build the L1 accumulator from scratch for the current position.
// This is an O(pieces × L1) operation; the search itself uses the incremental
// path and refreshes only when a king moves.
void nnue_refresh(const Position& pos, NNUEAccumulator& acc);

// Forward pass: L1 → (ClippedReLU) → L2 → (ClippedReLU) → L3.
// Returns centipawns from side-to-move's perspective.
// 'acc' must have been populated by nnue_refresh.
int nnue_forward(const NNUEAccumulator& acc, Color stm);

// Evaluate using the incremental accumulator chain stored in the position's
// StateInfo: walks back to the nearest computed accumulator and applies the
// recorded piece deltas, or refreshes a perspective from scratch when its own
// king moved.  Only StateInfo entries owned by the calling thread are written
// (the root state must have been prepared with nnue_prepare_root first).
int nnue_evaluate(const Position& pos);

// Make the position's current StateInfo hold a valid accumulator.  Call once
// on the root position before handing copies to search threads.
void nnue_prepare_root(const Position& pos);

// From-scratch evaluation that ignores the incremental state (for testing).
int nnue_evaluate_scratch(const Position& pos);

// Per-piece contribution map ("what does the network think each piece is worth
// here?").  out[sq] = score(position) - score(position without that piece), in
// centipawns from the side-to-move's perspective, for every non-king piece;
// INT32_MIN marks empty squares and kings.  Computed by subtracting the piece's
// feature from both accumulators (the first layer is linear), so each entry
// costs one forward pass.
void nnue_piece_values(const Position& pos, int32_t out[64]);

// Board-shaped text rendering of nnue_piece_values (one rank per line).
std::string nnue_heatmap(const Position& pos);
