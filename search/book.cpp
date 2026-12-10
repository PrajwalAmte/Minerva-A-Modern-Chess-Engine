#include "search/book.h"
#include "search/polyglot_keys.h"
#include "movegen/movegen.h"
#include "movegen/attacks.h"

#include <algorithm>
#include <fstream>
#include <random>

uint64_t polyglot_key(const Position& pos) {
    uint64_t key = 0;

    // Piece kinds run black pawn, white pawn, black knight, white knight, ...
    for (int c = WHITE; c <= BLACK; ++c)
        for (int pt = PAWN; pt <= KING; ++pt)
            for (Bitboard b = pos.pieces(static_cast<Color>(c), static_cast<PieceType>(pt)); b; ) {
                const Square sq = pop_lsb(b);
                key ^= POLYGLOT_RANDOM[64 * (2 * pt + (c == WHITE ? 1 : 0)) + sq];
            }

    const int cr = pos.castling_rights();
    if (cr & WK_SIDE) key ^= POLYGLOT_RANDOM[768];
    if (cr & WQ_SIDE) key ^= POLYGLOT_RANDOM[769];
    if (cr & BK_SIDE) key ^= POLYGLOT_RANDOM[770];
    if (cr & BQ_SIDE) key ^= POLYGLOT_RANDOM[771];

    // En passant counts only if a pawn can actually make the capture.
    const Color  us = pos.side_to_move();
    const Square ep = pos.ep_square();
    if (ep != SQ_NONE && (Attacks::pawn_attacks[flip(us)][ep] & pos.pieces(us, PAWN)))
        key ^= POLYGLOT_RANDOM[772 + file_of(ep)];

    if (us == WHITE) key ^= POLYGLOT_RANDOM[780];
    return key;
}

bool Book::load(const std::string& path) {
    entries_.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff size = f.tellg();
    if (size <= 0 || size % 16 != 0) return false;
    f.seekg(0);

    entries_.reserve(static_cast<size_t>(size / 16));
    unsigned char raw[16];
    // Entries are big-endian: key(8) move(2) weight(2) learn(4).
    while (f.read(reinterpret_cast<char*>(raw), sizeof raw)) {
        Entry e{0, 0, 0};
        for (int i = 0; i < 8; ++i) e.key = (e.key << 8) | raw[i];
        e.move   = static_cast<uint16_t>((raw[8]  << 8) | raw[9]);
        e.weight = static_cast<uint16_t>((raw[10] << 8) | raw[11]);
        entries_.push_back(e);
    }
    std::stable_sort(entries_.begin(), entries_.end(),
                     [](const Entry& a, const Entry& b) { return a.key < b.key; });
    return !entries_.empty();
}

// Decode a book move against the legal moves of 'pos'.
static Move decode(const Position& pos, uint16_t code, const MoveList& legal) {
    const Square from = static_cast<Square>((code >> 6) & 63);
    Square       to   = static_cast<Square>(code & 63);
    const int    promo = (code >> 12) & 7;          // 1 = knight ... 4 = queen

    // Polyglot writes castling as "king takes own rook".
    if (type_of(pos.piece_on(from)) == KING && pos.piece_on(to) != NO_PIECE
        && color_of(pos.piece_on(to)) == pos.side_to_move())
        to = make_square(file_of(to) > file_of(from) ? FILE_G : FILE_C, rank_of(from));

    for (Move m : legal) {
        if (m.from() != from || m.to() != to) continue;
        if (m.is_promotion() != (promo != 0)) continue;
        if (promo && m.promotion_piece() != static_cast<PieceType>(KNIGHT + promo - 1)) continue;
        return m;
    }
    return NULL_MOVE;
}

Move Book::probe(const Position& pos) const {
    if (entries_.empty()) return NULL_MOVE;
    const uint64_t key = polyglot_key(pos);
    auto it = std::lower_bound(entries_.begin(), entries_.end(), key,
                               [](const Entry& e, uint64_t k) { return e.key < k; });

    MoveList legal;
    generate_legal(pos, legal);
    std::vector<Move>   moves;
    std::vector<double> weights;
    for (; it != entries_.end() && it->key == key; ++it) {
        const Move m = decode(pos, it->move, legal);
        if (m.is_valid() && it->weight > 0) {
            moves.push_back(m);
            weights.push_back(it->weight);
        }
    }
    if (moves.empty()) return NULL_MOVE;

    static std::mt19937 rng{std::random_device{}()};
    std::discrete_distribution<size_t> pick(weights.begin(), weights.end());
    return moves[pick(rng)];
}
