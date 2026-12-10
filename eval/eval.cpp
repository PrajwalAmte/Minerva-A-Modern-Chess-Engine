#include "eval/eval.h"
#include "eval/eval_weights.h"
#include "nnue/nnue.h"
#include "movegen/attacks.h"
#include "core/bitboard.h"

#include <algorithm>

StyleWeights g_style;

namespace Eval {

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

//  Terms
static constexpr int BISHOP_PAIR_BONUS = 30;

// Balance of every term for the side to move.
static EvalBreakdown terms(const Position& pos) {
    const Color us = pos.side_to_move();
    EvalBreakdown bd;
    for (int c = WHITE; c <= BLACK; ++c) {
        const Color col  = static_cast<Color>(c);
        const int   sign = (col == us) ? 1 : -1;

        for (int pt = PAWN; pt <= QUEEN; ++pt)
            bd.material += sign * PIECE_VALUE[pt]
                         * popcount(pos.pieces(col, static_cast<PieceType>(pt)));

        bd.pawn_struct += sign * pawn_structure(pos, col);
        bd.mobility    += sign * mobility(pos, col);
        bd.king_safety += sign * king_safety(pos, col);
        bd.rook_files  += sign * rook_files(pos, col);
        bd.outposts    += sign * outposts(pos, col);

        if (popcount(pos.pieces(col, BISHOP)) >= 2)
            bd.bishop_pair += sign * BISHOP_PAIR_BONUS;
    }
    return bd;
}

static bool style_active() {
    const StyleWeights& w = g_style;
    return w.material || w.pawn_struct || w.mobility || w.king_safety || w.outposts;
}

static int style_score(const EvalBreakdown& bd) {
    const StyleWeights& w = g_style;
    return (bd.material * w.material + bd.pawn_struct * w.pawn_struct
            + bd.mobility * w.mobility + bd.king_safety * w.king_safety
            + bd.outposts * w.outposts) / 100;
}

//  Main evaluate
EvalBreakdown evaluate(const Position& pos) {
    EvalBreakdown bd = terms(pos);
    bd.network = nnue_evaluate(pos);
    bd.style   = style_score(bd);
    bd.total   = bd.network + bd.style;
    return bd;
}

int evaluate_fast(const Position& pos) {
    return style_active() ? evaluate(pos).total : nnue_evaluate(pos);
}

} // namespace Eval
