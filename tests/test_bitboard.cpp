#include "catch_amalgamated.hpp"
#include "core/bitboard.h"
#include "core/types.h"

TEST_CASE("Square encoding", "[types]") {
    CHECK(make_square(FILE_A, RANK_1) == A1);
    CHECK(make_square(FILE_H, RANK_8) == H8);
    CHECK(file_of(A1) == FILE_A);
    CHECK(rank_of(H8) == RANK_8);
    CHECK(file_of(E4) == FILE_E);
    CHECK(rank_of(E4) == RANK_4);
}

TEST_CASE("Piece encoding", "[types]") {
    CHECK(make_piece(WHITE, PAWN)   == W_PAWN);
    CHECK(make_piece(BLACK, QUEEN)  == B_QUEEN);
    CHECK(color_of(W_KING)  == WHITE);
    CHECK(color_of(B_ROOK)  == BLACK);
    CHECK(type_of(W_KNIGHT) == KNIGHT);
    CHECK(type_of(B_BISHOP) == BISHOP);
}

TEST_CASE("Flip color", "[types]") {
    CHECK(flip(WHITE) == BLACK);
    CHECK(flip(BLACK) == WHITE);
}

TEST_CASE("Move encoding", "[types]") {
    Move m = Move::make(E2, E4, FLAG_DOUBLE_PUSH);
    CHECK(m.from() == E2);
    CHECK(m.to()   == E4);
    CHECK(m.flags() == FLAG_DOUBLE_PUSH);
    CHECK(!m.is_capture());
    CHECK(!m.is_promotion());
}

TEST_CASE("Capture move flag", "[types]") {
    Move m = Move::make(E4, D5, FLAG_CAPTURE);
    CHECK(m.is_capture());
    CHECK(!m.is_promotion());
}

TEST_CASE("Promotion move flag", "[types]") {
    Move m = Move::make(E7, E8, FLAG_PROMO_Q);
    CHECK(m.is_promotion());
    CHECK(m.promotion_piece() == QUEEN);
    CHECK(!m.is_capture());
}

TEST_CASE("Null move sentinel", "[types]") {
    CHECK(NULL_MOVE.is_null());
    CHECK(!NULL_MOVE.is_valid());
}

TEST_CASE("Bitboard sq_bb", "[bitboard]") {
    CHECK(sq_bb(A1) == 1ULL);
    CHECK(sq_bb(H8) == (1ULL << 63));
    CHECK(popcount(sq_bb(E4)) == 1);
}

TEST_CASE("Bitboard popcount", "[bitboard]") {
    CHECK(popcount(BB_RANK_1) == 8);
    CHECK(popcount(BB_FILE_A) == 8);
    CHECK(popcount(BB_ALL) == 64);
    CHECK(popcount(BB_EMPTY) == 0);
}

TEST_CASE("Bitboard lsb/msb", "[bitboard]") {
    CHECK(lsb(sq_bb(A1)) == A1);
    CHECK(lsb(sq_bb(H8)) == H8);
    CHECK(msb(sq_bb(A1)) == A1);
    CHECK(msb(sq_bb(H8)) == H8);
    CHECK(lsb(BB_RANK_1) == A1);
    CHECK(msb(BB_RANK_1) == H1);
}

TEST_CASE("Bitboard pop_lsb", "[bitboard]") {
    Bitboard b = sq_bb(A1) | sq_bb(E4) | sq_bb(H8);
    Square s1 = pop_lsb(b);
    Square s2 = pop_lsb(b);
    Square s3 = pop_lsb(b);
    CHECK(s1 == A1);
    CHECK(s2 == E4);
    CHECK(s3 == H8);
    CHECK(b == BB_EMPTY);
}

TEST_CASE("Bitboard shifts", "[bitboard]") {
    // A1 shifted north is A2
    CHECK(shift_n(sq_bb(A1)) == sq_bb(A2));
    // H8 shifted north wraps off — result 0
    CHECK(shift_n(sq_bb(H8)) == BB_EMPTY);
    // H-file shifted east wraps off
    CHECK(shift_e(sq_bb(H4)) == BB_EMPTY);
    // A-file shifted west wraps off
    CHECK(shift_w(sq_bb(A4)) == BB_EMPTY);
}

TEST_CASE("Pawn attacks", "[bitboard]") {
    // White pawn on E4 attacks D5 and F5
    Bitboard e4 = sq_bb(E4);
    Bitboard wa = pawn_attacks(WHITE, e4);
    CHECK(wa & sq_bb(D5));
    CHECK(wa & sq_bb(F5));
    CHECK(popcount(wa) == 2);

    // White pawn on A4 only attacks B5 (A-file, no left wrap)
    Bitboard ba = pawn_attacks(WHITE, sq_bb(A4));
    CHECK(ba & sq_bb(B5));
    CHECK(popcount(ba) == 1);
}
