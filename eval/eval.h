#pragma once

#include "board/position.h"

#include <cstdlib>

// The score comes from the neural network.  The named terms below are facts
// about the position, used for explanations and for the personalities; they are
// not how the network arrives at its number.
struct EvalBreakdown {
    // Side-to-move balance of each term, in centipawns
    int material    = 0;
    int pawn_struct = 0;   // passed/doubled/isolated pawns
    int mobility    = 0;
    int king_safety = 0;   // open files near king
    int bishop_pair = 0;
    int rook_files  = 0;   // rook on open/semi-open file
    int outposts    = 0;   // knight outposts

    int network     = 0;   // neural network output
    int style       = 0;   // personality adjustment (0 for Default)
    int total       = 0;   // network + style: the score the search uses
};

namespace Eval {

// Score bounds
constexpr int INF       = 32000;   // above any material score
constexpr int MATE      = 31000;   // mate score base; actual = MATE - ply
constexpr int DRAW      = 0;

// Is this score a mate score?
inline bool is_mate(int score) { return std::abs(score) >= MATE - 500; }

// Evaluate from the side-to-move's perspective, with every term filled in.
EvalBreakdown evaluate(const Position& pos);

// The score alone, for the search: computes the terms only if a personality
// needs them.  Always equals evaluate(pos).total.
int evaluate_fast(const Position& pos);

} // namespace Eval
