#include "catch_amalgamated.hpp"
#include "board/position.h"
#include "movegen/movegen.h"
#include "movegen/magic.h"
#include "core/zobrist.h"
#include "search/search.h"

// Regression: queen promotions used to print a NUL byte instead of 'q' because
// the promotion piece-type enum was used as a 0-based index into "nbrq".
TEST_CASE("move_to_uci prints promotion suffixes", "[uci][promotion]") {
    Zobrist::init(); Magics::init();
    StateInfo st;
    Position p;
    p.set("8/P6k/8/8/8/8/7K/8 w - - 0 1", st);
    MoveList l; generate_legal(p, l);
    int seen = 0;
    for (int i = 0; i < l.size; ++i) {
        std::string u = move_to_uci(l.moves[i]);
        if (l.moves[i].from() == A7) {
            REQUIRE(u.size() == 5);
            REQUIRE(std::string("qrbn").find(u[4]) != std::string::npos);
            ++seen;
        }
    }
    REQUIRE(seen == 4);
    REQUIRE(move_to_uci(Move::make(A7, A8, FLAG_PROMO_Q)) == "a7a8q");
    REQUIRE(move_to_uci(Move::make(A7, A8, FLAG_PROMO_R)) == "a7a8r");
    REQUIRE(move_to_uci(Move::make(A7, A8, FLAG_PROMO_B)) == "a7a8b");
    REQUIRE(move_to_uci(Move::make(A7, A8, FLAG_PROMO_N)) == "a7a8n");
}
