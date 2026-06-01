#pragma once

#include "board/position.h"

// Per-component evaluation breakdown.
// Allows the search to cache static_eval and enables the explainability
// layer (tools/explain.cpp) to print each term individually.
struct EvalBreakdown {
    int material    = 0;   // raw piece values
    int pst         = 0;   // piece-square table bonuses
    int pawn_struct = 0;   // passed/doubled/isolated pawns
    int mobility    = 0;   // mobility bonus
    int king_safety = 0;   // open files near king
    int bishop_pair = 0;   // bishop pair bonus
    int rook_files  = 0;   // rook on open/semi-open file
    int outposts    = 0;   // knight outpost bonus
    int nnue        = 0;   // NNUE forward-pass output (0 when weights not loaded)
    int total       = 0;   // final score used by search: nnue if loaded, else classical sum
};

namespace Eval {

// Score bounds
constexpr int INF       = 32000;   // above any material score
constexpr int MATE      = 31000;   // mate score base; actual = MATE - ply
constexpr int DRAW      = 0;

// Is this score a mate score?
inline bool is_mate(int score) { return std::abs(score) >= MATE - 500; }

// Evaluate the position from the side-to-move's perspective.
// Returns a full breakdown; use .total for the scalar score.
EvalBreakdown evaluate(const Position& pos);

} // namespace Eval
