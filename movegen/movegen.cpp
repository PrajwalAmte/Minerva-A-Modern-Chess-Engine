#include "movegen/movegen.h"
#include "movegen/attacks.h"
#include "board/position.h"

// Internal helper: add all legal quiet moves for a set of destinations
static void push_moves(const Position& pos, MoveList& list,
                        Square from, Bitboard targets, MoveFlag flag) {
    (void)pos;
    for (Bitboard b = targets; b; ) {
        Square to = pop_lsb(b);
        list.push(Move::make(from, to, flag));
    }
}

// Legality check: make the move, check if king is in check, undo it.
// This is the simple, correct fallback. Hot-path optimization can follow.
static bool is_legal(Position& pos, Move m) {
    StateInfo si;
    pos.make_move(m, si);
    bool legal = !pos.attacked_by(pos.king_square(flip(pos.side_to_move())),
                                   pos.side_to_move());
    pos.undo_move(m);
    return legal;
}

// Pawn move generation helper — adds promotion variants
static void push_pawn_move(MoveList& list, Square from, Square to, bool is_promo, bool is_cap) {
    if (is_promo) {
        if (is_cap) {
            list.push(Move::make(from, to, FLAG_CAP_PROMO_Q));
            list.push(Move::make(from, to, FLAG_CAP_PROMO_R));
            list.push(Move::make(from, to, FLAG_CAP_PROMO_B));
            list.push(Move::make(from, to, FLAG_CAP_PROMO_N));
        } else {
            list.push(Move::make(from, to, FLAG_PROMO_Q));
            list.push(Move::make(from, to, FLAG_PROMO_R));
            list.push(Move::make(from, to, FLAG_PROMO_B));
            list.push(Move::make(from, to, FLAG_PROMO_N));
        }
    } else {
        list.push(Move::make(from, to, is_cap ? FLAG_CAPTURE : FLAG_QUIET));
    }
}

// generate_pseudo — fills pseudo-legal moves (may leave king in check)
static void generate_pseudo(const Position& pos, MoveList& list, bool captures_only) {
    const Color us   = pos.side_to_move();
    const Color them = flip(us);
    const Bitboard occ   = pos.pieces();
    const Bitboard ours  = pos.pieces(us);
    const Bitboard theirs = pos.pieces(them);
    const Bitboard empty  = ~occ;

    // --- Pawns ---
    {
        Bitboard pawns = pos.pieces(us, PAWN);
        const Rank promo_rank = (us == WHITE) ? RANK_7 : RANK_2;
        const Rank ep_rank    = (us == WHITE) ? RANK_5 : RANK_4;

        // Single push
        if (!captures_only) {
            Bitboard single = pawn_push(us, pawns) & empty;
            Bitboard promo  = single & (us == WHITE ? BB_RANK_8 : BB_RANK_1);
            Bitboard normal = single & ~(us == WHITE ? BB_RANK_8 : BB_RANK_1);

            for (Bitboard b = promo; b; ) {
                Square to = pop_lsb(b);
                Square from = static_cast<Square>(to + (us == WHITE ? -8 : 8));
                push_pawn_move(list, from, to, true, false);
            }
            for (Bitboard b = normal; b; ) {
                Square to = pop_lsb(b);
                Square from = static_cast<Square>(to + (us == WHITE ? -8 : 8));
                list.push(Move::make(from, to, FLAG_QUIET));
            }

            // Double push
            Bitboard start_rank = (us == WHITE) ? BB_RANK_2 : BB_RANK_7;
            Bitboard double_push = pawn_push(us, (pawns & start_rank)) & empty;
            double_push = pawn_push(us, double_push) & empty;
            for (Bitboard b = double_push; b; ) {
                Square to = pop_lsb(b);
                Square from = static_cast<Square>(to + (us == WHITE ? -16 : 16));
                list.push(Move::make(from, to, FLAG_DOUBLE_PUSH));
            }
        }

        // Captures
        {
            Bitboard left  = pawn_attacks_left(us, pawns)  & theirs;
            Bitboard right = pawn_attacks_right(us, pawns) & theirs;
            Bitboard promo_mask = (us == WHITE) ? BB_RANK_8 : BB_RANK_1;

            for (Bitboard b = left; b; ) {
                Square to   = pop_lsb(b);
                // left = shift_nw (WHITE, +7) or shift_sw (BLACK, -9)
                Square from = static_cast<Square>(to + (us == WHITE ? -7 : 9));
                push_pawn_move(list, from, to, (sq_bb(to) & promo_mask) != 0, true);
            }
            for (Bitboard b = right; b; ) {
                Square to   = pop_lsb(b);
                // right = shift_ne (WHITE, +9) or shift_se (BLACK, -7)
                Square from = static_cast<Square>(to + (us == WHITE ? -9 : 7));
                push_pawn_move(list, from, to, (sq_bb(to) & promo_mask) != 0, true);
            }
        }

        // En passant
        Square ep = pos.ep_square();
        if (ep != SQ_NONE) {
            Bitboard ep_attackers = Attacks::pawn_attacks[them][ep] & pawns;
            for (Bitboard b = ep_attackers; b; ) {
                Square from = pop_lsb(b);
                list.push(Move::make(from, ep, FLAG_EN_PASSANT));
            }
        }
    }

    // --- Knights ---
    for (Bitboard b = pos.pieces(us, KNIGHT); b; ) {
        Square from = pop_lsb(b);
        Bitboard targets = Attacks::knight_attacks[from] & ~ours;
        if (captures_only) targets &= theirs;
        for (Bitboard t = targets; t; ) {
            Square to = pop_lsb(t);
            list.push(Move::make(from, to, pos.piece_on(to) != NO_PIECE ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // --- Bishops ---
    for (Bitboard b = pos.pieces(us, BISHOP); b; ) {
        Square from = pop_lsb(b);
        Bitboard targets = Attacks::bishop_attacks(from, occ) & ~ours;
        if (captures_only) targets &= theirs;
        for (Bitboard t = targets; t; ) {
            Square to = pop_lsb(t);
            list.push(Move::make(from, to, pos.piece_on(to) != NO_PIECE ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // --- Rooks ---
    for (Bitboard b = pos.pieces(us, ROOK); b; ) {
        Square from = pop_lsb(b);
        Bitboard targets = Attacks::rook_attacks(from, occ) & ~ours;
        if (captures_only) targets &= theirs;
        for (Bitboard t = targets; t; ) {
            Square to = pop_lsb(t);
            list.push(Move::make(from, to, pos.piece_on(to) != NO_PIECE ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // --- Queens ---
    for (Bitboard b = pos.pieces(us, QUEEN); b; ) {
        Square from = pop_lsb(b);
        Bitboard targets = Attacks::queen_attacks(from, occ) & ~ours;
        if (captures_only) targets &= theirs;
        for (Bitboard t = targets; t; ) {
            Square to = pop_lsb(t);
            list.push(Move::make(from, to, pos.piece_on(to) != NO_PIECE ? FLAG_CAPTURE : FLAG_QUIET));
        }
    }

    // --- King ---
    {
        Square from = pos.king_square(us);
        Bitboard targets = Attacks::king_attacks[from] & ~ours;
        if (captures_only) targets &= theirs;
        for (Bitboard t = targets; t; ) {
            Square to = pop_lsb(t);
            list.push(Move::make(from, to, pos.piece_on(to) != NO_PIECE ? FLAG_CAPTURE : FLAG_QUIET));
        }

        // Castling (only in non-capture generation)
        if (!captures_only && !pos.in_check()) {
            int cr = pos.castling_rights();
            if (us == WHITE) {
                if ((cr & WK_SIDE) &&
                    !(occ & (sq_bb(F1) | sq_bb(G1))) &&
                    !pos.attacked_by(F1, them) && !pos.attacked_by(G1, them))
                    list.push(Move::make(E1, G1, FLAG_CASTLE_K));

                if ((cr & WQ_SIDE) &&
                    !(occ & (sq_bb(B1) | sq_bb(C1) | sq_bb(D1))) &&
                    !pos.attacked_by(C1, them) && !pos.attacked_by(D1, them))
                    list.push(Move::make(E1, C1, FLAG_CASTLE_Q));
            } else {
                if ((cr & BK_SIDE) &&
                    !(occ & (sq_bb(F8) | sq_bb(G8))) &&
                    !pos.attacked_by(F8, them) && !pos.attacked_by(G8, them))
                    list.push(Move::make(E8, G8, FLAG_CASTLE_K));

                if ((cr & BQ_SIDE) &&
                    !(occ & (sq_bb(B8) | sq_bb(C8) | sq_bb(D8))) &&
                    !pos.attacked_by(C8, them) && !pos.attacked_by(D8, them))
                    list.push(Move::make(E8, C8, FLAG_CASTLE_Q));
            }
        }
    }
}

// Public API

int generate_legal(const Position& pos, MoveList& list) {
    // Generate pseudo-legal moves directly into 'list', then filter in place.
    // Avoids a second MoveList on the stack (saves 1 KB per call frame).
    Position& mutable_pos = const_cast<Position&>(pos);

    list.size = 0;
    generate_pseudo(pos, list, false);

    int legal = 0;
    for (int i = 0; i < list.size; ++i) {
        if (is_legal(mutable_pos, list.moves[i]))
            list.moves[legal++] = list.moves[i];
    }
    list.size = legal;
    return legal;
}

int generate_captures(const Position& pos, MoveList& list) {
    Position& mutable_pos = const_cast<Position&>(pos);

    list.size = 0;
    generate_pseudo(pos, list, true);

    int legal = 0;
    for (int i = 0; i < list.size; ++i) {
        if (is_legal(mutable_pos, list.moves[i]))
            list.moves[legal++] = list.moves[i];
    }
    list.size = legal;
    return legal;
}
