#include "catch_amalgamated.hpp"
#include "board/position.h"
#include "movegen/movegen.h"
#include "movegen/magic.h"
#include "core/zobrist.h"

struct PerftFixture {
    PerftFixture() {
        static bool done = false;
        if (!done) {
            Zobrist::init();
            Magics::init();
            done = true;
        }
    }
};

static uint64_t perft(Position& pos, int depth) {
    if (depth == 0) return 1;
    MoveList list;
    generate_legal(pos, list);
    if (depth == 1) return static_cast<uint64_t>(list.size);
    uint64_t nodes = 0;
    StateInfo si;
    for (const Move m : list) {
        pos.make_move(m, si);
        nodes += perft(pos, depth - 1);
        pos.undo_move(m);
    }
    return nodes;
}

// Position 1: Starting position
// Reference: https://www.chessprogramming.org/Perft_Results
TEST_CASE_METHOD(PerftFixture, "Perft: startpos depth 1", "[perft]") {
    Position pos; StateInfo si; pos.set_startpos(si);
    CHECK(perft(pos, 1) == 20ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: startpos depth 2", "[perft]") {
    Position pos; StateInfo si; pos.set_startpos(si);
    CHECK(perft(pos, 2) == 400ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: startpos depth 3", "[perft]") {
    Position pos; StateInfo si; pos.set_startpos(si);
    CHECK(perft(pos, 3) == 8902ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: startpos depth 4", "[perft]") {
    Position pos; StateInfo si; pos.set_startpos(si);
    CHECK(perft(pos, 4) == 197281ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: startpos depth 5", "[perft]") {
    Position pos; StateInfo si; pos.set_startpos(si);
    CHECK(perft(pos, 5) == 4865609ULL);
}

// Position 2: Kiwipete — exercises castling, en passant, promotion
// r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1
TEST_CASE_METHOD(PerftFixture, "Perft: Kiwipete depth 1", "[perft]") {
    Position pos; StateInfo si;
    pos.set("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", si);
    CHECK(perft(pos, 1) == 48ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: Kiwipete depth 2", "[perft]") {
    Position pos; StateInfo si;
    pos.set("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", si);
    CHECK(perft(pos, 2) == 2039ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: Kiwipete depth 3", "[perft]") {
    Position pos; StateInfo si;
    pos.set("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", si);
    CHECK(perft(pos, 3) == 97862ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: Kiwipete depth 4", "[perft]") {
    Position pos; StateInfo si;
    pos.set("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", si);
    CHECK(perft(pos, 4) == 4085603ULL);
}

// Position 3: Pin and promotion stress test
// 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1
TEST_CASE_METHOD(PerftFixture, "Perft: pos3 depth 1", "[perft]") {
    Position pos; StateInfo si;
    pos.set("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", si);
    CHECK(perft(pos, 1) == 14ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: pos3 depth 2", "[perft]") {
    Position pos; StateInfo si;
    pos.set("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", si);
    CHECK(perft(pos, 2) == 191ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: pos3 depth 3", "[perft]") {
    Position pos; StateInfo si;
    pos.set("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", si);
    CHECK(perft(pos, 3) == 2812ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: pos3 depth 4", "[perft]") {
    Position pos; StateInfo si;
    pos.set("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", si);
    CHECK(perft(pos, 4) == 43238ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: pos3 depth 5", "[perft]") {
    Position pos; StateInfo si;
    pos.set("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", si);
    CHECK(perft(pos, 5) == 674624ULL);
}

// Position 4: CPW Position 5 — promotion + check stress test
// rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8
// Reference: https://www.chessprogramming.org/Perft_Results#Position_5
TEST_CASE_METHOD(PerftFixture, "Perft: pos4 depth 1", "[perft]") {
    Position pos; StateInfo si;
    pos.set("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", si);
    CHECK(perft(pos, 1) == 44ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: pos4 depth 2", "[perft]") {
    Position pos; StateInfo si;
    pos.set("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", si);
    CHECK(perft(pos, 2) == 1486ULL);
}
TEST_CASE_METHOD(PerftFixture, "Perft: pos4 depth 3", "[perft]") {
    Position pos; StateInfo si;
    pos.set("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", si);
    CHECK(perft(pos, 3) == 62379ULL);
}
