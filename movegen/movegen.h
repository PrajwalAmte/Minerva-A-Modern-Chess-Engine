#pragma once

#include "board/position.h"
#include "core/types.h"
#include <array>
#include <cstdint>

// MoveList — fixed-capacity move buffer used throughout the engine.
// Never allocates heap memory. MAX_MOVES=256 safely covers any legal position.
struct MoveList {
    static constexpr int MAX_MOVES = 256;
    std::array<Move, MAX_MOVES> moves;
    int size = 0;

    void push(Move m)         { moves[size++] = m; }
    Move* begin()             { return moves.data(); }
    Move* end()               { return moves.data() + size; }
    const Move* begin() const { return moves.data(); }
    const Move* end()   const { return moves.data() + size; }
};

// Move generation — fully legal (king cannot be left in check)
// Fills 'list' and returns the count.

// Generate all legal moves (quiet + captures)
int generate_legal(const Position& pos, MoveList& list);

// Generate only captures + promotions (for quiescence search)
int generate_captures(const Position& pos, MoveList& list);
