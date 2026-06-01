#include "catch_amalgamated.hpp"
#include "board/position.h"
#include "eval/eval.h"
#include "movegen/magic.h"
#include "core/zobrist.h"
#include "nnue/features.h"
#include "nnue/nnue.h"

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

TEST_CASE_METHOD(NNUEFixture, "halfkp_index: perspective changes index", "[nnue][features]") {
    // Same piece at same square but different perspective → different index
    int wi = halfkp_index(WHITE, E1, E4, PAWN, WHITE);
    int bi = halfkp_index(BLACK, E8, E4, PAWN, WHITE);
    CHECK(wi != bi);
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

// ── NNUE global state ────────────────────────────────────────────────────────

TEST_CASE_METHOD(NNUEFixture, "nnue_loaded: false before any load", "[nnue]") {
    nnue_free();  // ensure clean state
    REQUIRE_FALSE(nnue_loaded());
}

TEST_CASE_METHOD(NNUEFixture, "nnue_load: returns false for non-existent file", "[nnue]") {
    REQUIRE_FALSE(nnue_load("/tmp/nonexistent_nnue_weights_xyz.bin"));
    REQUIRE_FALSE(nnue_loaded());
}

TEST_CASE_METHOD(NNUEFixture, "nnue_free: safe to call when nothing loaded", "[nnue]") {
    nnue_free();
    REQUIRE_NOTHROW(nnue_free());
}

// ── Eval fallback ────────────────────────────────────────────────────────────

TEST_CASE_METHOD(NNUEFixture, "eval uses classical when NNUE not loaded", "[nnue][eval]") {
    nnue_free();

    Position pos;
    StateInfo si;
    pos.set_startpos(si);

    // Classical eval of startpos should be near 0 (symmetric)
    EvalBreakdown bd = Eval::evaluate(pos);
    REQUIRE(bd.nnue  == 0);
    REQUIRE(bd.total == 0);  // startpos is symmetric → classical total = 0
}

TEST_CASE_METHOD(NNUEFixture, "eval: nnue field is 0 without weights", "[nnue][eval]") {
    nnue_free();

    Position pos;
    StateInfo si;
    // Skew the position: remove a black pawn at e7 concept
    // Use a well-known skewed FEN instead
    pos.set("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", si);

    EvalBreakdown bd = Eval::evaluate(pos);
    REQUIRE(bd.nnue == 0);   // weights not loaded → NNUE field stays 0
    CHECK(bd.total != 0);    // classical eval should be non-zero for this position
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
