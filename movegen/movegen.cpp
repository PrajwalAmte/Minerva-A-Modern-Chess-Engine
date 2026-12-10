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

// Checkers and pins are computed once per position, so most moves are accepted
// or rejected with a few bit tests instead of being played on the board.
struct Legality {
    Color    us, them;
    Square   ksq;
    Bitboard checkers = 0;
    Bitboard pinned   = 0;
    Bitboard evasion  = ~0ULL;   // where a non-king move must land
    Bitboard pin_ray[64];        // valid only for squares in 'pinned'

    explicit Legality(const Position& pos)
        : us(pos.side_to_move()), them(flip(us)), ksq(pos.king_square(us)) {
        const Bitboard occ = pos.pieces();
        checkers = (Attacks::pawn_attacks[us][ksq] & pos.pieces(them, PAWN))
                 | (Attacks::knight_attacks[ksq]   & pos.pieces(them, KNIGHT));
        Bitboard block = 0;

        auto scan = [&](Bitboard snipers, auto attacks) {
            while (snipers) {
                const Square   sq      = pop_lsb(snipers);
                const Bitboard between = attacks(ksq, sq_bb(sq)) & attacks(sq, sq_bb(ksq));
                const Bitboard blockers = between & occ;
                if (!blockers) {
                    checkers |= sq_bb(sq);
                    block    |= between;
                } else if (!(blockers & (blockers - 1)) && (blockers & pos.pieces(us))) {
                    pinned |= blockers;
                    pin_ray[lsb(blockers)] = between | sq_bb(sq);
                }
            }
        };
        scan(Attacks::rook_attacks(ksq, 0)   & pos.pieces(them, ROOK, QUEEN),
             [](Square s, Bitboard o) { return Attacks::rook_attacks(s, o); });
        scan(Attacks::bishop_attacks(ksq, 0) & pos.pieces(them, BISHOP, QUEEN),
             [](Square s, Bitboard o) { return Attacks::bishop_attacks(s, o); });

        if (checkers)
            evasion = (checkers & (checkers - 1)) ? 0 : (checkers | block);
    }

    bool is_legal(Position& pos, Move m) const {
        const Square from = m.from(), to = m.to();

        if (from == ksq) {
            // Castling squares were verified during generation.
            if (m.is_castle()) return true;
            // Remove the king so sliders see through its old square.
            const Bitboard occ = (pos.pieces() ^ sq_bb(ksq)) | sq_bb(to);
            return !attacked_with_capture(pos, to, occ);
        }

        // En passant removes two pawns from one line; rare enough to just play it.
        if (m.is_en_passant()) {
            StateInfo si;
            pos.make_move(m, si);
            const bool ok = !pos.attacked_by(ksq, them);
            pos.undo_move(m);
            return ok;
        }

        if (!(evasion & sq_bb(to))) return false;
        return !(pinned & sq_bb(from)) || (pin_ray[from] & sq_bb(to));
    }

    // King destination: an enemy piece standing on 'to' is captured, so it no
    // longer attacks.
    bool attacked_with_capture(const Position& pos, Square to, Bitboard occ) const {
        const Bitboard alive = ~sq_bb(to);
        return (Attacks::pawn_attacks[us][to] & pos.pieces(them, PAWN)   & alive)
            || (Attacks::knight_attacks[to]   & pos.pieces(them, KNIGHT) & alive)
            || (Attacks::king_attacks[to]     & pos.pieces(them, KING))
            || (Attacks::bishop_attacks(to, occ) & pos.pieces(them, BISHOP, QUEEN) & alive)
            || (Attacks::rook_attacks(to, occ)   & pos.pieces(them, ROOK, QUEEN)   & alive);
    }
};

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

static int filter_legal(Position& pos, MoveList& list) {
    const Legality info(pos);
    int legal = 0;
    for (int i = 0; i < list.size; ++i)
        if (info.is_legal(pos, list.moves[i]))
            list.moves[legal++] = list.moves[i];
    list.size = legal;
    return legal;
}

int generate_legal(const Position& pos, MoveList& list) {
    // Generate pseudo-legal moves directly into 'list', then filter in place.
    list.size = 0;
    generate_pseudo(pos, list, false);
    return filter_legal(const_cast<Position&>(pos), list);
}

int generate_captures(const Position& pos, MoveList& list) {
    list.size = 0;
    generate_pseudo(pos, list, true);
    return filter_legal(const_cast<Position&>(pos), list);
}
