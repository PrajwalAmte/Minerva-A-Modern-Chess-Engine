#pragma once

#include "types.h"
#include <cstdint>
#include <string>
#include <bit>       // std::popcount, std::countr_zero (C++20)

// Bitboard type alias
using Bitboard = uint64_t;

constexpr Bitboard BB_EMPTY  = 0ULL;
constexpr Bitboard BB_ALL    = ~0ULL;
constexpr Bitboard BB_RANK_1 = 0x00000000000000FFULL;
constexpr Bitboard BB_RANK_2 = 0x000000000000FF00ULL;
constexpr Bitboard BB_RANK_7 = 0x00FF000000000000ULL;
constexpr Bitboard BB_RANK_8 = 0xFF00000000000000ULL;
constexpr Bitboard BB_FILE_A = 0x0101010101010101ULL;
constexpr Bitboard BB_FILE_B = 0x0202020202020202ULL;
constexpr Bitboard BB_FILE_G = 0x4040404040404040ULL;
constexpr Bitboard BB_FILE_H = 0x8080808080808080ULL;
constexpr Bitboard BB_LIGHT_SQUARES = 0x55AA55AA55AA55AAULL;
constexpr Bitboard BB_DARK_SQUARES  = 0xAA55AA55AA55AA55ULL;

// Precomputed per-square bitboards
constexpr Bitboard sq_bb(Square s) { return 1ULL << s; }

// Bit manipulation primitives

inline int popcount(Bitboard b) {
    return std::popcount(b);
}

// Index of least-significant bit (undefined if b==0)
inline Square lsb(Bitboard b) {
    return static_cast<Square>(std::countr_zero(b));
}

// Index of most-significant bit (undefined if b==0)
inline Square msb(Bitboard b) {
    return static_cast<Square>(63 ^ std::countl_zero(b));
}

// Pop the least-significant bit and return the square
inline Square pop_lsb(Bitboard& b) {
    Square s = lsb(b);
    b &= b - 1;
    return s;
}

// Shift helpers (safe: masked to avoid UB on zero-shift paths)

inline Bitboard shift_n(Bitboard b) { return b <<  8; }
inline Bitboard shift_s(Bitboard b) { return b >>  8; }
inline Bitboard shift_e(Bitboard b) { return (b & ~BB_FILE_H) << 1; }
inline Bitboard shift_w(Bitboard b) { return (b & ~BB_FILE_A) >> 1; }
inline Bitboard shift_ne(Bitboard b){ return (b & ~BB_FILE_H) << 9; }
inline Bitboard shift_nw(Bitboard b){ return (b & ~BB_FILE_A) << 7; }
inline Bitboard shift_se(Bitboard b){ return (b & ~BB_FILE_H) >> 7; }
inline Bitboard shift_sw(Bitboard b){ return (b & ~BB_FILE_A) >> 9; }

// Pawn push helpers (color-generic)
inline Bitboard pawn_push(Color c, Bitboard pawns) {
    return c == WHITE ? shift_n(pawns) : shift_s(pawns);
}
inline Bitboard pawn_attacks_left(Color c, Bitboard pawns) {
    return c == WHITE ? shift_nw(pawns) : shift_sw(pawns);
}
inline Bitboard pawn_attacks_right(Color c, Bitboard pawns) {
    return c == WHITE ? shift_ne(pawns) : shift_se(pawns);
}
inline Bitboard pawn_attacks(Color c, Bitboard pawns) {
    return pawn_attacks_left(c, pawns) | pawn_attacks_right(c, pawns);
}

// Square iteration macros for ergonomic use
// Usage:
//   for (Bitboard b = ...; b; ) { Square s = pop_lsb(b); ... }

// Debug printer
std::string bb_to_string(Bitboard b);
void        bb_print(Bitboard b);
