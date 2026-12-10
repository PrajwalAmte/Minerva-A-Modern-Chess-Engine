#include "catch_amalgamated.hpp"
#include "board/position.h"
#include "eval/eval.h"
#include "movegen/magic.h"
#include "core/zobrist.h"
#include "nnue/features.h"
#include "nnue/nnue.h"
#include "search/personality.h"

struct NNUEFixture {
    NNUEFixture() {
        static bool done = false;
        if (!done) {
            Zobrist::init();
            Magics::init();
            done = true;
        }
    }
};

// ── HalfKP feature index correctness ────────────────────────────────────────

TEST_CASE_METHOD(NNUEFixture, "halfkp_index: range [0, HALFKP_FEATURES)", "[nnue][features]") {
    // Spot-check all king squares with a pawn on e4
    for (int ksq = 0; ksq < 64; ++ksq) {
        for (int psq = 0; psq < 64; ++psq) {
            for (int pt = PAWN; pt <= QUEEN; ++pt) {
                for (int col = WHITE; col <= BLACK; ++col) {
                    for (int persp = WHITE; persp <= BLACK; ++persp) {
                        int idx = halfkp_index(
                            static_cast<Color>(persp),
                            static_cast<Square>(ksq),
                            static_cast<Square>(psq),
                            static_cast<PieceType>(pt),
                            static_cast<Color>(col));
                        REQUIRE(idx >= 0);
                        REQUIRE(idx < HALFKP_FEATURES);
                    }
                }
            }
        }
    }
}

TEST_CASE_METHOD(NNUEFixture, "halfkp_index: Black sees the board mirrored", "[nnue][features]") {
    // A White pawn on e4 seen by White equals a Black pawn on e5 seen by Black
    CHECK(halfkp_index(WHITE, E1, E4, PAWN, WHITE) == halfkp_index(BLACK, E8, E5, PAWN, BLACK));
    CHECK(halfkp_index(WHITE, G1, D5, KNIGHT, BLACK) == halfkp_index(BLACK, G8, D4, KNIGHT, WHITE));
}

TEST_CASE_METHOD(NNUEFixture, "halfkp_index: deterministic", "[nnue][features]") {
    int a = halfkp_index(WHITE, E1, D5, KNIGHT, BLACK);
    int b = halfkp_index(WHITE, E1, D5, KNIGHT, BLACK);
    REQUIRE(a == b);
}

TEST_CASE_METHOD(NNUEFixture, "halfkp_index: own vs opponent piece differ", "[nnue][features]") {
    // A WHITE pawn from WHITE's perspective should differ from a BLACK pawn
    int own = halfkp_index(WHITE, E1, E4, PAWN, WHITE);
    int opp = halfkp_index(WHITE, E1, E4, PAWN, BLACK);
    CHECK(own != opp);
}

// ── Network and evaluation ───────────────────────────────────────────────────

static int network_score(const char* fen) {
    StateInfo si;
    Position pos;
    pos.set(fen, si);
    return nnue_evaluate_scratch(pos);
}

static const char* START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

TEST_CASE_METHOD(NNUEFixture, "built-in network values material", "[nnue]") {
    nnue_use_builtin();
    const int start = network_score(START);
    CHECK(std::abs(start) < 100);
    CHECK(network_score("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1") > 600);
    CHECK(network_score("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1") < -600);
    CHECK(network_score("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/R1BQKBNR w KQkq - 0 1") < -200);
}

TEST_CASE_METHOD(NNUEFixture, "nnue_load: a failed load keeps the current network", "[nnue]") {
    const int before = network_score(START);
    REQUIRE_FALSE(nnue_load("/tmp/nonexistent_nnue_weights_xyz.bin"));
    REQUIRE(network_score(START) == before);
}

TEST_CASE_METHOD(NNUEFixture, "Default scores exactly the network; personalities add style", "[nnue][eval]") {
    StateInfo si;
    Position pos;
    // White has a passed, isolated pawn and open files next to the Black king
    pos.set("6k1/8/8/3P4/8/8/5PPP/6K1 w - - 0 1", si);

    Personality::reset_to_defaults();
    EvalBreakdown bd = Eval::evaluate(pos);
    CHECK(bd.style == 0);
    CHECK(bd.total == bd.network);
    CHECK(Eval::evaluate_fast(pos) == bd.network);

    for (const char* name : {"aggressive", "positional", "defensive"}) {
        REQUIRE(Personality::load_profile_by_name(name));
        bd = Eval::evaluate(pos);
        CHECK(bd.style != 0);
        CHECK(Eval::evaluate_fast(pos) == bd.total);
    }
    Personality::reset_to_defaults();
}

// ── for_each_halfkp_feature coverage ────────────────────────────────────────

TEST_CASE_METHOD(NNUEFixture, "for_each_halfkp_feature: startpos has 30 features", "[nnue][features]") {
    Position pos;
    StateInfo si;
    pos.set_startpos(si);

    int count = 0;
    for_each_halfkp_feature(pos, WHITE, [&](int /*idx*/) { ++count; });
    // 30 non-king pieces in the startpos (32 total − 2 kings)
    REQUIRE(count == 30);
}

TEST_CASE_METHOD(NNUEFixture, "for_each_halfkp_feature: all indices in range", "[nnue][features]") {
    Position pos;
    StateInfo si;
    pos.set_startpos(si);

    bool all_ok = true;
    for_each_halfkp_feature(pos, WHITE, [&](int idx) {
        if (idx < 0 || idx >= HALFKP_FEATURES) all_ok = false;
    });
    REQUIRE(all_ok);
}
