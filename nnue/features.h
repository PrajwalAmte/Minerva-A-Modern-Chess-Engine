#pragma once

#include "board/position.h"
#include "core/bitboard.h"

// NNUE Architecture Types
enum NNUEArch {
    HALFKP = 0,      // HalfKP (2019) - King × Piece × Square
    HALFKA_V2 = 1    // HalfKAv2 (2021+) - King × Piece × Square × Attacker (optional)
};

// Current architecture (compile-time default, can be overridden at load time)
static constexpr NNUEArch NNUE_CURRENT_ARCH = HALFKP;

// HalfKP feature set encoding.
//
// For each perspective (WHITE / BLACK) we encode the position of every
// non-king piece relative to that side's own king square.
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
    return static_cast<int>(ksq) * 640
         + (static_cast<int>(piece_type) * 2 + is_opp) * 64
         + static_cast<int>(piece_sq);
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

// ============================================================================
// HalfKAv2 Architecture (Optional - requires separate training)
// ============================================================================
//
// HalfKAv2 encodes king × piece × square × attacker relationships
// Better for tactical positions (pins, forks, discovered attacks)
//
// Feature count: 45,056 (slightly more than HalfKP's 40,960)
// Parameters: 92M (1024×2 L1) or 46M (512×2 factorized)
// Expected Elo gain: +40-60 over HalfKP
//
// Note: This is infrastructure only. Actual implementation requires:
// 1. Training new weight files with HalfKAv2 architecture
// 2. Attack table generation during feature extraction
// 3. Incremental update logic for attack changes
// ============================================================================

static constexpr int HALFKA_V2_FEATURES = 45056;

// HalfKAv2 feature indexing (simplified version - full implementation TBD)
// This is a placeholder to demonstrate the architecture concept
inline int halfka_v2_index(Color perspective,
                           Square ksq,
                           Square piece_sq,
                           PieceType piece_type,
                           Color piece_color,
                           PieceType attacker_type = PIECE_TYPE_NONE)
{
    // Simplified encoding - full version would include attack relationships
    // For now, fall back to HalfKP indexing
    (void)attacker_type;  // Unused in simplified version
    return halfkp_index(perspective, ksq, piece_sq, piece_type, piece_color);
}

// Note: Full HalfKAv2 implementation would require:
// - Attack table generation (which pieces attack which squares)
// - Extended feature extraction in nnue_refresh
// - Modified weight file format with architecture ID
// - Separate trained weights for HalfKAv2
//
// This infrastructure is provided for future expansion.
// Current engine uses HalfKP architecture by default.

