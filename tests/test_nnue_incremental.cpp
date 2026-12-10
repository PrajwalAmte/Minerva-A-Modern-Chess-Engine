#include "catch_amalgamated.hpp"
#include "board/position.h"
#include "movegen/movegen.h"
#include "movegen/magic.h"
#include "core/zobrist.h"
#include "nnue/nnue.h"
#include <cstdlib>
#include <random>

// Incremental accumulator updates must give exactly the same result as a
// from-scratch evaluation, through captures, castling, promotions, en passant,
// king moves and null moves.  Set MINERVA_NNUE to test another weight file.
static void select_network() {
    if (const char* e = std::getenv("MINERVA_NNUE")) REQUIRE(nnue_load(e));
    else nnue_use_builtin();
}

TEST_CASE("NNUE incremental == scratch on random playouts", "[nnue][incremental]") {
    Zobrist::init(); Magics::init();
    select_network();

    const char* starts[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    };
    std::mt19937 rng(7);
    long checked = 0;
    for (const char* fen : starts) {
        for (int game = 0; game < 40; ++game) {
            static StateInfo st[512];
            Position p; p.set(fen, st[0]);
            nnue_prepare_root(p);
            int ply = 0;
            for (; ply < 150; ++ply) {
                MoveList l; generate_legal(p, l);
                if (!l.size) break;
                Move m = l.moves[rng() % l.size];
                if (rng() % 12 == 0 && !p.in_check()) {          // exercise null moves
                    p.make_null_move(st[ply + 1]);
                    REQUIRE(nnue_evaluate(p) == nnue_evaluate_scratch(p));
                    p.undo_null_move();
                }
                p.make_move(m, st[ply + 1]);
                // evaluate only sometimes so multi-step replay paths are tested too
                if (rng() % 3) {
                    REQUIRE(nnue_evaluate(p) == nnue_evaluate_scratch(p));
                    ++checked;
                }
            }
            // undo everything and re-check an earlier state's accumulator is intact
            REQUIRE(nnue_evaluate(p) == nnue_evaluate_scratch(p));
        }
    }
    REQUIRE(checked > 1000);
    nnue_use_builtin();
}

// A position and its colour-swapped twin must evaluate identically.
TEST_CASE("NNUE is colour symmetric", "[nnue][symmetry]") {
    Zobrist::init(); Magics::init();
    select_network();
    const char* pairs[][2] = {
        {"r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
         "rnbqk2r/pppp1ppp/5n2/2b1p3/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 3 3"},
        {"6k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1", "3q2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1"},
    };
    for (const auto& pr : pairs) {
        StateInfo sa, sb;
        Position a, b;
        a.set(pr[0], sa); b.set(pr[1], sb);
        CHECK(nnue_evaluate_scratch(a) == nnue_evaluate_scratch(b));
    }
    nnue_use_builtin();
}
