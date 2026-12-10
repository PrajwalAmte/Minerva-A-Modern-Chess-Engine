#include "board/position.h"
#include "movegen/attacks.h"
#include <sstream>
#include <iomanip>

// Castling rights mask: for any square that changes (king or rook moves/is
// captured), AND out the corresponding castling right bits.
//
// Indexed by square. Most squares are ANY_CASTLING (no effect), but the
// four rook initial squares and two king initial squares clear specific bits.
const int Position::castling_rights_mask_[64] = {
    // a1=WQ, e1=WK+WQ, h1=WK
    ~WQ_SIDE,      ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ~(WK_SIDE|WQ_SIDE), ANY_CASTLING, ANY_CASTLING, ~WK_SIDE,
    // ranks 2–7: no effect
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ANY_CASTLING, ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    // a8=BQ, e8=BK+BQ, h8=BK
    ~BQ_SIDE,      ANY_CASTLING, ANY_CASTLING, ANY_CASTLING,
    ~(BK_SIDE|BQ_SIDE), ANY_CASTLING, ANY_CASTLING, ~BK_SIDE,
};

// Internal piece placement helpers
void Position::put_piece(Piece p, Square s) {
    Bitboard mask = sq_bb(s);
    bb_[type_of(p)] |= mask;
    occ_[color_of(p)] |= mask;
    board_[s] = p;
}

void Position::remove_piece(Square s) {
    Piece p = board_[s];
    Bitboard mask = sq_bb(s);
    bb_[type_of(p)] ^= mask;
    occ_[color_of(p)] ^= mask;
    board_[s] = NO_PIECE;
}

void Position::move_piece(Square from, Square to) {
    Piece p = board_[from];
    Bitboard mask = sq_bb(from) | sq_bb(to);
    bb_[type_of(p)]   ^= mask;
    occ_[color_of(p)] ^= mask;
    board_[to]   = p;
    board_[from] = NO_PIECE;
}

// attacked_by — is square s attacked by any piece of color 'attacker'?
bool Position::attacked_by(Square s, Color attacker) const {
    Bitboard occ = pieces();

    // Pawns
    if (Attacks::pawn_attacks[flip(attacker)][s] & pieces(attacker, PAWN))
        return true;

    // Knights
    if (Attacks::knight_attacks[s] & pieces(attacker, KNIGHT))
        return true;

    // King
    if (Attacks::king_attacks[s] & pieces(attacker, KING))
        return true;

    // Bishops + Queen (diagonal)
    if (Attacks::bishop_attacks(s, occ) & pieces(attacker, BISHOP, QUEEN))
        return true;

    // Rooks + Queen (orthogonal)
    if (Attacks::rook_attacks(s, occ) & pieces(attacker, ROOK, QUEEN))
        return true;

    return false;
}

// make_move
void Position::make_move(Move m, StateInfo& new_si) {
    // Inherit state
    new_si.prev            = si_;
    new_si.hash            = si_->hash;
    new_si.castling_rights = si_->castling_rights;
    new_si.halfmove_clock  = si_->halfmove_clock + 1;
    new_si.ep_square       = SQ_NONE;
    new_si.captured        = NO_PIECE;
    new_si.dirty_n         = 0;
    new_si.acc_computed[0] = new_si.acc_computed[1] = false;
    si_ = &new_si;

    const Color us   = stm_;
    const Color them = flip(us);
    const Square from = m.from();
    const Square to   = m.to();
    const uint32_t flags = m.flags();
    const Piece moving = board_[from];
    const PieceType pt = type_of(moving);

    // Step 1: XOR out old ep + castling keys from hash
    if (si_->prev->ep_square != SQ_NONE)
        si_->hash ^= Zobrist::en_passant[file_of(si_->prev->ep_square)];
    si_->hash ^= Zobrist::castling[si_->prev->castling_rights];

    // Step 2: Handle captures (before moving, so the destination piece is present)
    if (flags == FLAG_EN_PASSANT) {
        // En passant: captured pawn is not on 'to', it's one rank behind
        Square cap_sq = static_cast<Square>(to + (us == WHITE ? -8 : 8));
        new_si.captured = board_[cap_sq];
        si_->hash ^= Zobrist::piece[new_si.captured][cap_sq];
        new_si.dirty_piece[new_si.dirty_n] = new_si.captured;
        new_si.dirty_from[new_si.dirty_n]  = cap_sq;
        new_si.dirty_to[new_si.dirty_n++]  = SQ_NONE;
        remove_piece(cap_sq);
        new_si.halfmove_clock = 0;
    } else if (m.is_capture()) {
        new_si.captured = board_[to];
        si_->hash ^= Zobrist::piece[new_si.captured][to];
        new_si.dirty_piece[new_si.dirty_n] = new_si.captured;
        new_si.dirty_from[new_si.dirty_n]  = to;
        new_si.dirty_to[new_si.dirty_n++]  = SQ_NONE;
        remove_piece(to);
        new_si.halfmove_clock = 0;
    }

    // Step 3: Move the piece
    if (flags == FLAG_CASTLE_K || flags == FLAG_CASTLE_Q) {
        // Move king
        si_->hash ^= Zobrist::piece[moving][from];
        new_si.dirty_piece[new_si.dirty_n] = moving;
        new_si.dirty_from[new_si.dirty_n]  = from;
        new_si.dirty_to[new_si.dirty_n++]  = to;
        move_piece(from, to);
        si_->hash ^= Zobrist::piece[moving][to];

        // Move rook
        Square rook_from, rook_to;
        if (flags == FLAG_CASTLE_K) {
            rook_from = make_square(FILE_H, rank_of(from));
            rook_to   = make_square(FILE_F, rank_of(from));
        } else {
            rook_from = make_square(FILE_A, rank_of(from));
            rook_to   = make_square(FILE_D, rank_of(from));
        }
        Piece rook = board_[rook_from];
        new_si.dirty_piece[new_si.dirty_n] = rook;
        new_si.dirty_from[new_si.dirty_n]  = rook_from;
        new_si.dirty_to[new_si.dirty_n++]  = rook_to;
        si_->hash ^= Zobrist::piece[rook][rook_from];
        move_piece(rook_from, rook_to);
        si_->hash ^= Zobrist::piece[rook][rook_to];
    } else if (m.is_promotion()) {
        PieceType promo_pt = m.promotion_piece();
        Piece promo_piece  = make_piece(us, promo_pt);
        si_->hash ^= Zobrist::piece[moving][from];
        new_si.dirty_piece[new_si.dirty_n] = moving;
        new_si.dirty_from[new_si.dirty_n]  = from;
        new_si.dirty_to[new_si.dirty_n++]  = SQ_NONE;
        new_si.dirty_piece[new_si.dirty_n] = promo_piece;
        new_si.dirty_from[new_si.dirty_n]  = SQ_NONE;
        new_si.dirty_to[new_si.dirty_n++]  = to;
        remove_piece(from);
        put_piece(promo_piece, to);
        si_->hash ^= Zobrist::piece[promo_piece][to];
        new_si.halfmove_clock = 0;
    } else {
        si_->hash ^= Zobrist::piece[moving][from];
        new_si.dirty_piece[new_si.dirty_n] = moving;
        new_si.dirty_from[new_si.dirty_n]  = from;
        new_si.dirty_to[new_si.dirty_n++]  = to;
        move_piece(from, to);
        si_->hash ^= Zobrist::piece[moving][to];
        if (pt == PAWN) new_si.halfmove_clock = 0;
    }

    // Step 4: Update en passant square
    if (flags == FLAG_DOUBLE_PUSH) {
        Square ep = static_cast<Square>(from + (us == WHITE ? 8 : -8));
        si_->ep_square = ep;
        si_->hash ^= Zobrist::en_passant[file_of(ep)];
    }

    // Step 5: Update castling rights
    si_->castling_rights &= castling_rights_mask_[from] & castling_rights_mask_[to];
    si_->hash ^= Zobrist::castling[si_->castling_rights];

    // Step 6: Flip side to move
    stm_ = them;
    si_->hash ^= Zobrist::side;
    if (stm_ == WHITE) ++fullmove_;
}

// undo_move
void Position::undo_move(Move m) {
    const Color them = stm_;              // side that just moved
    const Color us   = flip(them);
    const Square from = m.from();
    const Square to   = m.to();
    const uint32_t flags = m.flags();

    // Flip side back
    stm_ = us;
    if (them == WHITE) --fullmove_;

    if (flags == FLAG_CASTLE_K || flags == FLAG_CASTLE_Q) {
        // Undo rook move
        Square rook_from, rook_to;
        if (flags == FLAG_CASTLE_K) {
            rook_from = make_square(FILE_H, rank_of(to));
            rook_to   = make_square(FILE_F, rank_of(to));
        } else {
            rook_from = make_square(FILE_A, rank_of(to));
            rook_to   = make_square(FILE_D, rank_of(to));
        }
        move_piece(rook_to, rook_from);
        // Undo king move
        move_piece(to, from);
    } else if (m.is_promotion()) {
        // Remove promoted piece, restore pawn
        remove_piece(to);
        put_piece(make_piece(us, PAWN), from);
        if (si_->captured != NO_PIECE) {
            put_piece(si_->captured, to);
        }
    } else {
        move_piece(to, from);
        if (flags == FLAG_EN_PASSANT) {
            Square cap_sq = static_cast<Square>(to + (us == WHITE ? -8 : 8));
            put_piece(si_->captured, cap_sq);
        } else if (si_->captured != NO_PIECE) {
            put_piece(si_->captured, to);
        }
    }

    // Restore state from previous StateInfo
    si_ = si_->prev;
}

// Null move (used in search for null-move pruning)
void Position::make_null_move(StateInfo& new_si) {
    new_si.prev            = si_;
    new_si.hash            = si_->hash;
    new_si.castling_rights = si_->castling_rights;
    new_si.halfmove_clock  = si_->halfmove_clock;
    new_si.ep_square       = SQ_NONE;
    new_si.captured        = NO_PIECE;
    new_si.dirty_n         = 0;
    new_si.acc_computed[0] = new_si.acc_computed[1] = false;

    if (si_->ep_square != SQ_NONE)
        new_si.hash ^= Zobrist::en_passant[file_of(si_->ep_square)];

    new_si.hash ^= Zobrist::side;
    si_ = &new_si;
    stm_ = flip(stm_);
}

void Position::undo_null_move() {
    stm_ = flip(stm_);
    si_  = si_->prev;
}

// to_string — ASCII board diagram

static const char PIECE_CHAR[] = "PNBRQKpnbrqk.";

std::string Position::to_string() const {
    std::ostringstream out;
    out << '\n';
    for (int r = 7; r >= 0; --r) {
        out << (r + 1) << "  ";
        for (int f = 0; f < 8; ++f) {
            Piece p = board_[make_square(static_cast<File>(f), static_cast<Rank>(r))];
            out << PIECE_CHAR[p] << ' ';
        }
        out << '\n';
    }
    out << "\n   a b c d e f g h\n";
    out << "\nFEN: " << to_fen() << "\n";
    return out.str();
}
