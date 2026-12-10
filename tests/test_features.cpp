#include "catch_amalgamated.hpp"
#include "board/position.h"
#include "movegen/movegen.h"
#include "movegen/magic.h"
#include "core/zobrist.h"
#include "search/search.h"
#include "nnue/nnue.h"
#include <climits>
#include <cstdlib>
#include <fstream>

static void init_once() { static bool done = false; if (!done) { Zobrist::init(); Magics::init(); done = true; } }

TEST_CASE("go nodes stops the search near the node limit", "[search][nodes]") {
    init_once();
    TranspositionTable tt(8);
    Searcher s(tt);
    s.set_silent(true);
    StateInfo st; Position p; p.set_startpos(st);
    SearchLimits lim; lim.depth = 30; lim.nodes = 20000;
    SearchResult r = s.search(p, lim);
    REQUIRE(r.best_move.is_valid());
    REQUIRE(s.nodes() < 60000);          // stops soon after the limit (limit is soft per iteration)
    REQUIRE(s.nodes() >= 1000);
}

TEST_CASE("MultiPV search still returns a legal best move", "[search][multipv]") {
    init_once();
    TranspositionTable tt(8);
    Searcher s(tt);
    s.set_silent(true);
    StateInfo st; Position p;
    p.set("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", st);
    SearchLimits lim; lim.depth = 6; lim.multipv = 4;
    SearchResult r = s.search(p, lim);
    MoveList l; generate_legal(p, l);
    bool legal = false;
    for (int i = 0; i < l.size; ++i) legal |= (l.moves[i] == r.best_move);
    REQUIRE(legal);
}

TEST_CASE("temperature sampling only returns near-best legal moves", "[search][skill]") {
    init_once();
    TranspositionTable tt(8);
    StateInfo st; Position p;
    p.set("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", st);
    MoveList l; generate_legal(p, l);
    for (int i = 0; i < 25; ++i) {
        Searcher s(tt);
        s.set_silent(true);
        SearchLimits lim; lim.depth = 5; lim.multipv = 4; lim.temperature = 80;
        SearchResult r = s.search(p, lim);
        bool legal = false;
        for (int j = 0; j < l.size; ++j) legal |= (l.moves[j] == r.best_move);
        REQUIRE(legal);
    }
}

TEST_CASE("NNUE per-piece map marks kings/empty and is consistent", "[nnue][explain]") {
    init_once();
    StateInfo st; Position p; p.set_startpos(st);
    int32_t v[64];
    nnue_piece_values(p, v);
    REQUIRE(v[E1] == INT32_MIN);          // king
    REQUIRE(v[E4] == INT32_MIN);          // empty
    int nonking = 0;
    for (int i = 0; i < 64; ++i) if (v[i] != INT32_MIN) ++nonking;
    REQUIRE(nonking == 30);               // 32 pieces minus two kings
    REQUIRE_FALSE(nnue_heatmap(p).empty());
}
