#include "board/position.h"
#include <sstream>
#include <stdexcept>

// FEN piece character → Piece
static Piece fen_char_to_piece(char c) {
    switch (c) {
        case 'P': return W_PAWN;   case 'N': return W_KNIGHT;
        case 'B': return W_BISHOP; case 'R': return W_ROOK;
        case 'Q': return W_QUEEN;  case 'K': return W_KING;
        case 'p': return B_PAWN;   case 'n': return B_KNIGHT;
        case 'b': return B_BISHOP; case 'r': return B_ROOK;
        case 'q': return B_QUEEN;  case 'k': return B_KING;
        default:  return NO_PIECE;
    }
}

static char piece_to_fen_char(Piece p) {
    static const char table[] = "PNBRQKpnbrqk-";
    return table[p];
}

// Position::set — parse a FEN string into the position
void Position::set(const std::string& fen, StateInfo& si) {
    // Clear board
    for (auto& bb : bb_)    bb = 0;
    for (auto& occ : occ_)  occ = 0;
    for (auto& p : board_)  p = NO_PIECE;
    fullmove_ = 1;
    si_       = &si;

    si.prev           = nullptr;
    si.ep_square      = SQ_NONE;
    si.castling_rights= NO_CASTLING;
    si.halfmove_clock = 0;
    si.captured       = NO_PIECE;
    si.dirty_n        = 0;
    si.acc_computed[0] = si.acc_computed[1] = false;
    si.hash           = 0;

    std::istringstream ss(fen);
    std::string token;

    // 1. Piece placement
    ss >> token;
    int sq = A8;  // FEN starts at rank 8, file A
    for (char c : token) {
        if (c == '/') {
            // Move down one rank (each rank is 8 squares; sq was advanced left-to-right)
            // After finishing rank r, next char '/' — sq is now at start of rank r-1
            // We adjust: go back to file A of next-lower rank.
            // sq started at rankstart; after 8 files sq = rankstart+8
            // so we want sq = (rank - 1)*8 ... but let's just track properly:
            // We set sq relative to rank index.
            // Actually: sq advances +1 per file. After '/', go to next rank down.
            sq -= 16;  // back 8 for the 8 files, then 8 more for next rank
        } else if (c >= '1' && c <= '8') {
            sq += (c - '0');
        } else {
            Piece p = fen_char_to_piece(c);
            if (p != NO_PIECE) {
                put_piece(p, static_cast<Square>(sq));
                si.hash ^= Zobrist::piece[p][sq];
            }
            ++sq;
        }
    }

    // 2. Side to move
    ss >> token;
    stm_ = (token == "b") ? BLACK : WHITE;
    if (stm_ == BLACK) si.hash ^= Zobrist::side;

    // 3. Castling rights
    ss >> token;
    si.castling_rights = NO_CASTLING;
    if (token != "-") {
        for (char c : token) {
            switch (c) {
                case 'K': si.castling_rights |= WK_SIDE; break;
                case 'Q': si.castling_rights |= WQ_SIDE; break;
                case 'k': si.castling_rights |= BK_SIDE; break;
                case 'q': si.castling_rights |= BQ_SIDE; break;
            }
        }
    }
    si.hash ^= Zobrist::castling[si.castling_rights];

    // --- 4. En passant ---
    ss >> token;
    si.ep_square = SQ_NONE;
    if (token != "-" && token.size() >= 2) {
        File f = static_cast<File>(token[0] - 'a');
        Rank r = static_cast<Rank>(token[1] - '1');
        si.ep_square = make_square(f, r);
        si.hash ^= Zobrist::en_passant[f];
    }

    // --- 5. Halfmove clock ---
    if (ss >> token) si.halfmove_clock = std::stoi(token);

    // --- 6. Fullmove number ---
    if (ss >> token) fullmove_ = std::stoi(token);
}

void Position::set_startpos(StateInfo& si) {
    set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", si);
}

// Position::to_fen
std::string Position::to_fen() const {
    std::ostringstream fen;

    // Piece placement
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = board_[make_square(static_cast<File>(f), static_cast<Rank>(r))];
            if (p == NO_PIECE) {
                ++empty;
            } else {
                if (empty) { fen << empty; empty = 0; }
                fen << piece_to_fen_char(p);
            }
        }
        if (empty) fen << empty;
        if (r > 0) fen << '/';
    }

    // Side to move
    fen << ' ' << (stm_ == WHITE ? 'w' : 'b') << ' ';

    // Castling
    int cr = si_->castling_rights;
    if (cr == NO_CASTLING) {
        fen << '-';
    } else {
        if (cr & WK_SIDE) fen << 'K';
        if (cr & WQ_SIDE) fen << 'Q';
        if (cr & BK_SIDE) fen << 'k';
        if (cr & BQ_SIDE) fen << 'q';
    }

    // En passant
    fen << ' ';
    if (si_->ep_square == SQ_NONE) {
        fen << '-';
    } else {
        fen << static_cast<char>('a' + file_of(si_->ep_square))
            << static_cast<char>('1' + rank_of(si_->ep_square));
    }

    fen << ' ' << si_->halfmove_clock << ' ' << fullmove_;
    return fen.str();
}
