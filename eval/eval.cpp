#include "eval/eval.h"
#include "nnue/nnue.h"
#include "movegen/attacks.h"
#include "movegen/movegen.h"
#include "core/bitboard.h"

namespace Eval {

//  Piece-square tables 
// Values in centipawns, from White's perspective (A1=index 0, H8=index 63).
// Each table encodes a positional bonus/penalty for a piece on that square.
// Black uses the same table but mirrored vertically (index ^ 56).

// clang-format off

static constexpr int PST_PAWN[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
     50,  50,  50,  50,  50,  50,  50,  50,
     10,  10,  20,  30,  30,  20,  10,  10,
      5,   5,  10,  25,  25,  10,   5,   5,
      0,   0,   0,  20,  20,   0,   0,   0,
      5,  -5, -10,   0,   0, -10,  -5,   5,
      5,  10,  10, -20, -20,  10,  10,   5,
      0,   0,   0,   0,   0,   0,   0,   0,
};

static constexpr int PST_KNIGHT[64] = {
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   0,   0,   0, -20, -40,
    -30,   0,  10,  15,  15,  10,   0, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -30,   0,  15,  20,  20,  15,   0, -30,
    -30,   5,  10,  15,  15,  10,   5, -30,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
};

static constexpr int PST_BISHOP[64] = {
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,  10,  10,   5,   0, -10,
    -10,   5,   5,  10,  10,   5,   5, -10,
    -10,   0,  10,  10,  10,  10,   0, -10,
    -10,  10,  10,  10,  10,  10,  10, -10,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
};

static constexpr int PST_ROOK[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
      5,  10,  10,  10,  10,  10,  10,   5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
      0,   0,   0,   5,   5,   0,   0,   0,
};

static constexpr int PST_QUEEN[64] = {
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,   5,   5,   5,   0, -10,
     -5,   0,   5,   5,   5,   5,   0,  -5,
      0,   0,   5,   5,   5,   5,   0,  -5,
    -10,   5,   5,   5,   5,   5,   0, -10,
    -10,   0,   5,   0,   0,   0,   0, -10,
    -20, -10, -10,  -5,  -5, -10, -10, -20,
};

// King: middlegame (hide in corner, castled)
static constexpr int PST_KING_MG[64] = {
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
     20,  20,   0,   0,   0,   0,  20,  20,
     20,  30,  10,   0,   0,  10,  30,  20,
};

// King: endgame (centralise)
static constexpr int PST_KING_EG[64] = {
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10,   0,   0, -10, -20, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -30,   0,   0,   0,   0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
};

// clang-format on

// Mirror a square vertically (for Black, who uses White tables from their own
// perspective): rank 1 ↔ rank 8, rank 2 ↔ rank 7, etc.
static constexpr int mirror(int sq) { return sq ^ 56; }

// Retrieve the PST value for 'piece' on 'sq' from 'color's perspective.
// 'phase' in [0,256]: 0=endgame, 256=middlegame.
static int pst_score(PieceType pt, Color c, Square sq, int phase) {
    int idx = (c == WHITE) ? sq : mirror(sq);
    switch (pt) {
        case PAWN:   return PST_PAWN[idx];
        case KNIGHT: return PST_KNIGHT[idx];
        case BISHOP: return PST_BISHOP[idx];
        case ROOK:   return PST_ROOK[idx];
        case QUEEN:  return PST_QUEEN[idx];
        case KING: {
            // Blend MG and EG king tables
            int mg = PST_KING_MG[idx];
            int eg = PST_KING_EG[idx];
            return (mg * phase + eg * (256 - phase)) / 256;
        }
        default: return 0;
    }
}

//  Game phase 
// Estimate how far into the middlegame we are (256 = full opening/mid,
// 0 = pure endgame). Based on total non-pawn material remaining.
static int game_phase(const Position& pos) {
    // Weights: knight=1, bishop=1, rook=2, queen=4 (max=24)
    int npm = popcount(pos.pieces(KNIGHT)) * 1
            + popcount(pos.pieces(BISHOP)) * 1
            + popcount(pos.pieces(ROOK))   * 2
            + popcount(pos.pieces(QUEEN))  * 4;
    // Clamp and scale to [0,256]
    if (npm > 24) npm = 24;
    return (npm * 256) / 24;
}

//  Pawn structure 
static constexpr int DOUBLED_PAWN_PENALTY  = -15;
static constexpr int ISOLATED_PAWN_PENALTY = -20;
static constexpr int PASSED_PAWN_BONUS[8]  = { 0, 10, 20, 35, 55, 80, 110, 0 };

// Files adjacent to a given file
static constexpr Bitboard adjacent_files(int f) {
    Bitboard bb = 0;
    if (f > 0) bb |= (0x0101010101010101ULL << (f - 1));
    if (f < 7) bb |= (0x0101010101010101ULL << (f + 1));
    return bb;
}

static int pawn_structure(const Position& pos, Color us) {
    const Color them  = flip(us);
    Bitboard our_pawns  = pos.pieces(us,   PAWN);
    Bitboard their_pawns = pos.pieces(them, PAWN);
    int score = 0;

    for (Bitboard b = our_pawns; b; ) {
        Square sq  = pop_lsb(b);
        int    f   = file_of(sq);
        int    r   = rank_of(sq);
        int    rel = (us == WHITE) ? r : (7 - r); // rank from our perspective

        // Doubled: another friendly pawn on the same file
        Bitboard file_bb = 0x0101010101010101ULL << f;
        if (popcount(our_pawns & file_bb) > 1)
            score += DOUBLED_PAWN_PENALTY;

        // Isolated: no friendly pawns on adjacent files
        if (!(our_pawns & adjacent_files(f)))
            score += ISOLATED_PAWN_PENALTY;

        // Passed: no opposing pawn in front of us on same or adjacent files
        Bitboard in_front;
        if (us == WHITE) {
            // squares on ranks above sq on same and adjacent files
            in_front = 0;
            for (int rr = r + 1; rr <= 7; ++rr)
                in_front |= (0xFFULL << (rr * 8));
            in_front &= (file_bb | adjacent_files(f));
        } else {
            in_front = 0;
            for (int rr = 0; rr < r; ++rr)
                in_front |= (0xFFULL << (rr * 8));
            in_front &= (file_bb | adjacent_files(f));
        }
        if (!(their_pawns & in_front))
            score += PASSED_PAWN_BONUS[rel];
    }
    return score;
}

//  Mobility 
static constexpr int MOBILITY_WEIGHT = 3; // centipawns per legal square

static int mobility(const Position& pos, Color us) {
    const Bitboard occ  = pos.pieces();
    const Bitboard ours = pos.pieces(us);
    int mob = 0;

    for (Bitboard b = pos.pieces(us, KNIGHT); b; )
        mob += popcount(Attacks::knight_attacks[pop_lsb(b)] & ~ours);

    for (Bitboard b = pos.pieces(us, BISHOP); b; )
        mob += popcount(Attacks::bishop_attacks(pop_lsb(b), occ) & ~ours);

    for (Bitboard b = pos.pieces(us, ROOK); b; )
        mob += popcount(Attacks::rook_attacks(pop_lsb(b), occ) & ~ours);

    for (Bitboard b = pos.pieces(us, QUEEN); b; )
        mob += popcount(Attacks::queen_attacks(pop_lsb(b), occ) & ~ours);

    return mob * MOBILITY_WEIGHT;
}

//  King safety 
// Penalty for open/semi-open files adjacent to the king.
static constexpr int OPEN_FILE_NEAR_KING_PENALTY = -25;

static int king_safety(const Position& pos, Color us) {
    Square ksq = pos.king_square(us);
    int    kf  = file_of(ksq);
    int score  = 0;

    Bitboard all_pawns = pos.pieces(PAWN);

    for (int f = std::max(0, kf - 1); f <= std::min(7, kf + 1); ++f) {
        Bitboard file_bb = 0x0101010101010101ULL << f;
        if (!(all_pawns & file_bb))
            score += OPEN_FILE_NEAR_KING_PENALTY;
    }

    return score;
}

//  Rook on open / semi-open file 
static constexpr int ROOK_OPEN_FILE_BONUS      = 20;
static constexpr int ROOK_SEMI_OPEN_FILE_BONUS = 10;

static int rook_files(const Position& pos, Color us) {
    const Color  them       = flip(us);
    Bitboard our_pawns   = pos.pieces(us,   PAWN);
    Bitboard their_pawns = pos.pieces(them, PAWN);
    int score = 0;

    for (Bitboard b = pos.pieces(us, ROOK); b; ) {
        int f = file_of(pop_lsb(b));
        Bitboard file_bb = 0x0101010101010101ULL << f;
        if (!(our_pawns & file_bb)) {
            if (!(their_pawns & file_bb))
                score += ROOK_OPEN_FILE_BONUS;
            else
                score += ROOK_SEMI_OPEN_FILE_BONUS;
        }
    }
    return score;
}

//  Knight outpost 
// A knight is on an outpost when it sits on rank 4–6 (relative) and cannot
// be attacked by any enemy pawn.  Defended by a friendly pawn earns extra.
static constexpr int KNIGHT_OUTPOST_BONUS            = 20;
static constexpr int KNIGHT_OUTPOST_DEFENDED_BONUS   = 10;

static int outposts(const Position& pos, Color us) {
    const Color  them       = flip(us);
    Bitboard their_pawns = pos.pieces(them, PAWN);
    Bitboard our_pawns   = pos.pieces(us,   PAWN);
    int score = 0;

    for (Bitboard b = pos.pieces(us, KNIGHT); b; ) {
        Square sq       = pop_lsb(b);
        int    rel_rank = (us == WHITE) ? rank_of(sq) : (7 - rank_of(sq));

        // Meaningful outpost squares: ranks 4–6 (0-indexed: 3–5)
        if (rel_rank < 3 || rel_rank > 5) continue;

        // Enemy pawns must not be able to kick the knight off the square.
        // sq is attacked by an enemy pawn iff a friendly pawn on sq would
        // attack those enemy pawns (by symmetry of diagonal attack).
        if (Attacks::pawn_attacks[us][sq] & their_pawns) continue;

        score += KNIGHT_OUTPOST_BONUS;

        // Additional bonus if a friendly pawn defends the outpost square.
        if (Attacks::pawn_attacks[them][sq] & our_pawns)
            score += KNIGHT_OUTPOST_DEFENDED_BONUS;
    }
    return score;
}

//  Bishop pair bonus 
static constexpr int BISHOP_PAIR_BONUS = 30;

//  Main evaluate 
EvalBreakdown evaluate(const Position& pos) {
    const Color us = pos.side_to_move();
    int phase      = game_phase(pos);

    EvalBreakdown bd;

    for (int c = WHITE; c <= BLACK; ++c) {
        Color col = static_cast<Color>(c);
        int sign  = (col == us) ? 1 : -1;

        // Material + PST
        for (int pt = PAWN; pt <= KING; ++pt) {
            PieceType ptype = static_cast<PieceType>(pt);
            int mat = PIECE_VALUE[pt];
            for (Bitboard b = pos.pieces(col, ptype); b; ) {
                Square sq = pop_lsb(b);
                bd.material += sign * mat;
                bd.pst      += sign * pst_score(ptype, col, sq, phase);
            }
        }

        bd.pawn_struct += sign * pawn_structure(pos, col);
        bd.mobility    += sign * mobility(pos, col);
        bd.king_safety += sign * king_safety(pos, col);
        bd.rook_files  += sign * rook_files(pos, col);
        bd.outposts    += sign * outposts(pos, col);

        if (popcount(pos.pieces(col, BISHOP)) >= 2)
            bd.bishop_pair += sign * BISHOP_PAIR_BONUS;
    }

    const int classical = bd.material + bd.pst + bd.pawn_struct + bd.mobility
                        + bd.king_safety + bd.bishop_pair + bd.rook_files + bd.outposts;

    if (nnue_loaded()) {
        bd.nnue  = nnue_evaluate(pos);
        bd.total = bd.nnue;
    } else {
        bd.total = classical;
    }
    return bd;
}

} // namespace Eval
