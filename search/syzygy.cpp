#include "search/syzygy.h"
#include "movegen/movegen.h"
#include "third_party/fathom/tbprobe.h"

#include <algorithm>

namespace Syzygy {

namespace {

int g_limit = 7;

bool covered(const Position& pos) {
    return max_pieces() > 0 && pos.castling_rights() == 0
        && popcount(pos.pieces()) <= max_pieces();
}

// 50-move-rule wins and losses (cursed / blessed) are draws over the board.
int to_wdl(unsigned r) { return r == TB_WIN ? 1 : r == TB_LOSS ? -1 : 0; }

Bitboard both(const Position& pos, PieceType pt) { return pos.pieces(pt); }

} // namespace

bool init(const std::string& path) {
    return tb_init(path.c_str()) && TB_LARGEST > 0;
}

void close() { tb_free(); TB_LARGEST = 0; }

int max_pieces() { return std::min(static_cast<int>(TB_LARGEST), g_limit); }

void set_limit(int pieces) { g_limit = pieces; }

bool probe_wdl(const Position& pos, int& wdl) {
    if (pos.halfmove_clock() != 0 || !covered(pos)) return false;
    const Square ep = pos.ep_square();
    const unsigned r = tb_probe_wdl(
        pos.pieces(WHITE), pos.pieces(BLACK),
        both(pos, KING), both(pos, QUEEN), both(pos, ROOK),
        both(pos, BISHOP), both(pos, KNIGHT), both(pos, PAWN),
        0, 0, ep == SQ_NONE ? 0 : static_cast<unsigned>(ep),
        pos.side_to_move() == WHITE);
    if (r == TB_RESULT_FAILED) return false;
    wdl = to_wdl(r);
    return true;
}

Move probe_root(const Position& pos, int& wdl) {
    if (!covered(pos)) return NULL_MOVE;
    const Square ep = pos.ep_square();
    const unsigned r = tb_probe_root(
        pos.pieces(WHITE), pos.pieces(BLACK),
        both(pos, KING), both(pos, QUEEN), both(pos, ROOK),
        both(pos, BISHOP), both(pos, KNIGHT), both(pos, PAWN),
        static_cast<unsigned>(pos.halfmove_clock()), 0,
        ep == SQ_NONE ? 0 : static_cast<unsigned>(ep),
        pos.side_to_move() == WHITE, nullptr);
    if (r == TB_RESULT_FAILED || r == TB_RESULT_CHECKMATE || r == TB_RESULT_STALEMATE)
        return NULL_MOVE;

    const Square from = static_cast<Square>(TB_GET_FROM(r));
    const Square to   = static_cast<Square>(TB_GET_TO(r));
    const unsigned promo = TB_GET_PROMOTES(r);     // 1 = queen ... 4 = knight

    MoveList legal;
    generate_legal(pos, legal);
    for (Move m : legal) {
        if (m.from() != from || m.to() != to) continue;
        if (m.is_promotion() != (promo != TB_PROMOTES_NONE)) continue;
        if (promo && m.promotion_piece() != static_cast<PieceType>(QUEEN + 1 - promo)) continue;
        wdl = to_wdl(TB_GET_WDL(r));
        return m;
    }
    return NULL_MOVE;
}

} // namespace Syzygy
