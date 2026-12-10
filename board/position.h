#pragma once

#include "core/types.h"
#include "core/bitboard.h"
#include "core/zobrist.h"
#include "nnue/nnue_arch.h"
#include <array>
#include <cstdint>
#include <string>

// Castling rights — 4 bits: WK | WQ | BK | BQ
enum CastlingRight : int {
    NO_CASTLING  = 0,
    WK_SIDE      = 1,
    WQ_SIDE      = 2,
    BK_SIDE      = 4,
    BQ_SIDE      = 8,
    ANY_CASTLING = 15
};

// StateInfo — state that cannot be reconstructed from the board alone.
// Stored per-ply on the search stack (as a linked list via 'prev').
struct StateInfo {
    // Irreversible state
    uint64_t    hash;
    Square      ep_square;         // SQ_NONE when no en-passant
    int         castling_rights;   // CastlingRight bitmask
    int         halfmove_clock;    // 50-move counter
    Piece       captured;          // piece captured on this move (NO_PIECE if quiet)

    // Pointer to previous state (for undo)
    StateInfo*  prev = nullptr;

    // NNUE incremental-update bookkeeping.  make_move records which pieces
    // changed (kings included); the accumulator is filled lazily on evaluation.
    // dirty_from/dirty_to == SQ_NONE means the piece was added/removed.
    int         dirty_n = 0;
    Piece       dirty_piece[3];
    Square      dirty_from[3];
    Square      dirty_to[3];
    bool        acc_computed[2] = {false, false};   // [WHITE], [BLACK]
    NNUEAccumulator acc;
};

// Position — the board state.
// Owns no heap memory; StateInfo is provided by the caller.
class Position {
public:
    // Construction
    Position() = default;

    // Set to a given FEN (defined in fen.cpp); also resets si chain.
    void set(const std::string& fen, StateInfo& si);

    // Standard starting position
    void set_startpos(StateInfo& si);

    // Board queries
    [[nodiscard]] Bitboard pieces() const              { return occ_[0] | occ_[1]; }
    [[nodiscard]] Bitboard pieces(Color c) const       { return occ_[c]; }
    [[nodiscard]] Bitboard pieces(PieceType pt) const  { return bb_[pt]; }
    [[nodiscard]] Bitboard pieces(Color c, PieceType pt) const {
        return bb_[pt] & occ_[c];
    }
    [[nodiscard]] Bitboard pieces(Color c, PieceType p1, PieceType p2) const {
        return (bb_[p1] | bb_[p2]) & occ_[c];
    }

    [[nodiscard]] Piece   piece_on(Square s)  const { return board_[s]; }
    [[nodiscard]] bool    empty(Square s)     const { return board_[s] == NO_PIECE; }
    [[nodiscard]] Color   side_to_move()      const { return stm_; }
    [[nodiscard]] int     castling_rights()   const { return si_->castling_rights; }
    [[nodiscard]] Square  ep_square()         const { return si_->ep_square; }
    [[nodiscard]] int     halfmove_clock()    const { return si_->halfmove_clock; }
    [[nodiscard]] const StateInfo* state_ptr()  const { return si_; }
    [[nodiscard]] int     fullmove_number()   const { return fullmove_; }
    [[nodiscard]] uint64_t hash()             const { return si_->hash; }

    [[nodiscard]] Square  king_square(Color c) const {
        return lsb(pieces(c, KING));
    }

    // Is the given square attacked by 'attacker' side?
    // (Defined in position.cpp, uses attack tables.)
    [[nodiscard]] bool attacked_by(Square s, Color attacker) const;

    // Is the side to move in check?
    [[nodiscard]] bool in_check() const {
        return attacked_by(king_square(stm_), flip(stm_));
    }

    // Move application
    void make_move(Move m, StateInfo& new_si);
    void undo_move(Move m);

    // Make/undo a null move (used by null-move pruning in search)
    void make_null_move(StateInfo& new_si);
    void undo_null_move();

    // Helpers
    std::string to_fen()    const;
    std::string to_string() const;  // human-readable board diagram

private:
    // Piece placement helpers — always call in pairs to keep occ_ in sync
    void put_piece(Piece p, Square s);
    void remove_piece(Square s);
    void move_piece(Square from, Square to);

    // Data members

    // 6 bitboards, one per piece type; color determined via occ_
    Bitboard bb_[6] = {};

    // Occupancy per color (redundant but kept in sync for speed)
    Bitboard occ_[2] = {};

    // Mailbox: piece on each square (NO_PIECE if empty)
    Piece board_[64] = {};

    // Side to move
    Color stm_ = WHITE;

    // Current StateInfo (stack managed by caller)
    StateInfo* si_ = nullptr;

    // Full-move counter (starts at 1, increments after Black's move)
    int fullmove_ = 1;

    // Castling rights lookup: given a square that changed, what castling
    // rights bits should be ANDed out? (Covers rook + king initial squares.)
    static const int castling_rights_mask_[64];
};
