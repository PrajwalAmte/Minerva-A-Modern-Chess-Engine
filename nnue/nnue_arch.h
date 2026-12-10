#pragma once
#include <cstdint>

// Network architecture constants.
// These MUST match the values used during training (they are embedded in the
// arch_hash field of the weight file so a mismatch is detected on load).
static constexpr int NNUE_FT_IN    = 40960;  // HalfKP features per perspective
static constexpr int NNUE_L1       = 512;    // Feature-transformer output neurons
static constexpr int NNUE_L2       = 32;     // First hidden layer width
static constexpr int NNUE_FT_SHIFT = 2;      // Accumulator is stored 4x finer than the 0..127 activation
static constexpr int NNUE_L2_SHIFT = 6;      // Right-shift applied after L2 accumulation
static constexpr int NNUE_SCALE    = 400;    // Divide L3 output by this -> centipawns
static constexpr int NNUE_FEATURES = 2;      // Input meaning: Black mirrored, inputs [side to move | other]

// L1 accumulator for both perspectives (lives inside StateInfo so it is
// updated incrementally along the make/undo chain).
struct NNUEAccumulator {
    int16_t white[NNUE_L1];  // white-king perspective activations
    int16_t black[NNUE_L1];  // black-king perspective activations
};
