#include "catch_amalgamated.hpp"
#include "board/position.h"
#include "movegen/magic.h"
#include "core/zobrist.h"

// Initialize engine once for all FEN tests
struct EngineFixture {
    EngineFixture() {
        static bool done = false;
        if (!done) {
            Zobrist::init();
            Magics::init();
            done = true;
        }
    }
};

TEST_CASE_METHOD(EngineFixture, "FEN round-trip: startpos", "[fen]") {
    Position pos;
    StateInfo si;
    const std::string start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    pos.set(start_fen, si);
    CHECK(pos.to_fen() == start_fen);
}

TEST_CASE_METHOD(EngineFixture, "FEN round-trip: Kiwipete", "[fen]") {
    Position pos;
    StateInfo si;
    const std::string fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    pos.set(fen, si);
    CHECK(pos.to_fen() == fen);
}

TEST_CASE_METHOD(EngineFixture, "FEN: correct side to move", "[fen]") {
    Position pos;
    StateInfo si;
    pos.set("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", si);
    CHECK(pos.side_to_move() == BLACK);
    CHECK(pos.ep_square() == E3);
}

TEST_CASE_METHOD(EngineFixture, "FEN: castling rights", "[fen]") {
    Position pos;
    StateInfo si;

    pos.set("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", si);
    CHECK(pos.castling_rights() == (WK_SIDE | WQ_SIDE | BK_SIDE | BQ_SIDE));

    pos.set("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1", si);
    CHECK(pos.castling_rights() == (WK_SIDE | BQ_SIDE));

    pos.set("r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1", si);
    CHECK(pos.castling_rights() == NO_CASTLING);
}

TEST_CASE_METHOD(EngineFixture, "FEN: piece placement", "[fen]") {
    Position pos;
    StateInfo si;
    pos.set_startpos(si);

    CHECK(pos.piece_on(E1) == W_KING);
    CHECK(pos.piece_on(E8) == B_KING);
    CHECK(pos.piece_on(A1) == W_ROOK);
    CHECK(pos.piece_on(H8) == B_ROOK);
    CHECK(pos.piece_on(D1) == W_QUEEN);
    CHECK(pos.piece_on(D8) == B_QUEEN);

    // Rank 3 should be empty
    for (int f = 0; f < 8; ++f)
        CHECK(pos.piece_on(make_square(static_cast<File>(f), RANK_3)) == NO_PIECE);
}

TEST_CASE_METHOD(EngineFixture, "Zobrist hash: same position = same hash", "[fen]") {
    Position p1, p2;
    StateInfo s1, s2;
    p1.set_startpos(s1);
    p2.set_startpos(s2);
    CHECK(p1.hash() == p2.hash());
}

TEST_CASE_METHOD(EngineFixture, "Zobrist hash: different positions = different hash", "[fen]") {
    Position p1, p2;
    StateInfo s1, s2;
    p1.set("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", s1);
    p2.set_startpos(s2);
    CHECK(p1.hash() != p2.hash());
}
