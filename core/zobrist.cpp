#include "core/zobrist.h"
#include <random>

namespace Zobrist {

uint64_t piece[12][64];
uint64_t castling[16];
uint64_t en_passant[8];
uint64_t side;

void init() {
    // Use a fixed seed so the hash keys are reproducible across runs.
    // This matters for regression tests: TT hit rates and perft node counts
    // must be deterministic. Do NOT use std::random_device here.
    std::mt19937_64 rng(0xDEADBEEFCAFEBABEULL);

    for (auto& row : piece)
        for (auto& key : row)
            key = rng();

    for (auto& key : castling)
        key = rng();

    for (auto& key : en_passant)
        key = rng();

    side = rng();
}

} // namespace Zobrist
