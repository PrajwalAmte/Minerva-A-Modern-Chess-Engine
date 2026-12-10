#pragma once

#include "board/position.h"
#include "core/bitboard.h"

// HalfKP feature set encoding.
//
// For each perspective (WHITE / BLACK) we encode the position of every
// non-king piece relative to that side's own king square.  Black's perspective
// sees the board flipped top to bottom (sq ^ 56), so a position and its
// colour-swapped twin produce the same features.
//
//   index = king_sq * 640
//         + (piece_type * 2 + is_opponent) * 64
//         + piece_sq
//
//   piece_type ∈ {PAWN=0, KNIGHT=1, BISHOP=2, ROOK=3, QUEEN=4}  (KING excluded)
//   is_opponent = (piece_color != perspective) ? 1 : 0
//
// Total = 64 king squares × 10 oriented piece types × 64 squares = 40,960

static constexpr int HALFKP_FEATURES = 40960;

// Compute the feature index for one piece from one perspective's king square.
// piece_type must be in [PAWN, QUEEN].
inline int halfkp_index(Color perspective,
                        Square ksq,
                        Square piece_sq,
                        PieceType piece_type,
                        Color piece_color)
{
    const int is_opp = (piece_color != perspective) ? 1 : 0;
    const int flip = (perspective == BLACK) ? 56 : 0;
    return (static_cast<int>(ksq) ^ flip) * 640
         + (static_cast<int>(piece_type) * 2 + is_opp) * 64
         + (static_cast<int>(piece_sq) ^ flip);
}

// Iterate over all non-king pieces in pos and call fn(Color perspective,
// Square ksq, Square piece_sq, PieceType piece_type, Color piece_color).
// Used by init_from_scratch to add feature contributions.
template <typename Fn>
inline void for_each_halfkp_feature(const Position& pos, Color perspective, Fn fn)
{
    const Square ksq = pos.king_square(perspective);
    for (int c = WHITE; c <= BLACK; ++c) {
        const Color col = static_cast<Color>(c);
        for (int pt = PAWN; pt <= QUEEN; ++pt) {
            const PieceType ptype = static_cast<PieceType>(pt);
            for (Bitboard b = pos.pieces(col, ptype); b; ) {
                const Square sq = pop_lsb(b);
                fn(halfkp_index(perspective, ksq, sq, ptype, col));
            }
        }
    }
}
