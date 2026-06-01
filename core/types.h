#pragma once

#include <cstdint>
#include <cassert>

// Fundamental scalar types

// All square indices are 0–63, A1=0, H1=7, A8=56, H8=63
// Layout:   file = sq & 7   rank = sq >> 3
enum Square : int {
    A1, B1, C1, D1, E1, F1, G1, H1,
    A2, B2, C2, D2, E2, F2, G2, H2,
    A3, B3, C3, D3, E3, F3, G3, H3,
    A4, B4, C4, D4, E4, F4, G4, H4,
    A5, B5, C5, D5, E5, F5, G5, H5,
    A6, B6, C6, D6, E6, F6, G6, H6,
    A7, B7, C7, D7, E7, F7, G7, H7,
    A8, B8, C8, D8, E8, F8, G8, H8,
    SQ_NONE = 64
};

enum File : int { FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H };
enum Rank : int { RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8 };

enum Color : int { WHITE = 0, BLACK = 1, COLOR_NONE = 2 };
enum PieceType : int {
    PAWN = 0, KNIGHT, BISHOP, ROOK, QUEEN, KING,
    PIECE_TYPE_NONE = 6
};

// Piece encodes both color and type.
// Encoding: piece = color * 6 + piece_type
// White pieces: 0–5, Black pieces: 6–11, NO_PIECE = 12
enum Piece : int {
    W_PAWN = 0, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN = 6, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    NO_PIECE = 12
};

// Move encoding — 32-bit for alignment safety
//
// bits  0– 5 : from square (6)
// bits  6–11 : to square   (6)
// bits 12–15 : flags       (4)
//
// Flag encoding (4 bits, clean & unambiguous):
//   0000 (0x0) = quiet
//   0001 (0x1) = double pawn push
//   0010 (0x2) = king-side castling
//   0011 (0x3) = queen-side castling
//   0100 (0x4) = capture
//   0101 (0x5) = en passant capture
//   1000 (0x8) = knight promotion (quiet)
//   1001 (0x9) = bishop promotion (quiet)
//   1010 (0xA) = rook   promotion (quiet)
//   1011 (0xB) = queen  promotion (quiet)
//   1100 (0xC) = knight capture promotion
//   1101 (0xD) = bishop capture promotion
//   1110 (0xE) = rook   capture promotion
//   1111 (0xF) = queen  capture promotion
//
// Detection helpers:
//   is_capture:   flags == 0x4  OR  flags >= 0xC  (i.e., pure capture or cap-promo)
//   is_promotion: flags >= 0x8
//   is_en_passant: flags == 0x5
//   is_castle:    flags == 0x2 or 0x3

enum MoveFlag : uint32_t {
    FLAG_QUIET        = 0x0,
    FLAG_DOUBLE_PUSH  = 0x1,
    FLAG_CASTLE_K     = 0x2,
    FLAG_CASTLE_Q     = 0x3,
    FLAG_CAPTURE      = 0x4,
    FLAG_EN_PASSANT   = 0x5,
    FLAG_PROMO_N      = 0x8,
    FLAG_PROMO_B      = 0x9,
    FLAG_PROMO_R      = 0xA,
    FLAG_PROMO_Q      = 0xB,
    FLAG_CAP_PROMO_N  = 0xC,
    FLAG_CAP_PROMO_B  = 0xD,
    FLAG_CAP_PROMO_R  = 0xE,
    FLAG_CAP_PROMO_Q  = 0xF,
};

struct Move {
    uint32_t data = 0;

    Move() = default;
    explicit Move(uint32_t raw) : data(raw) {}

    static Move make(Square from, Square to, MoveFlag flag = FLAG_QUIET) {
        return Move{ static_cast<uint32_t>(from)
                   | (static_cast<uint32_t>(to) << 6)
                   | (static_cast<uint32_t>(flag) << 12) };
    }

    [[nodiscard]] Square from()  const { return static_cast<Square>( data        & 0x3F); }
    [[nodiscard]] Square to()    const { return static_cast<Square>((data >> 6)  & 0x3F); }
    [[nodiscard]] uint32_t flags() const { return (data >> 12) & 0xF; }

    [[nodiscard]] bool is_capture()   const { uint32_t f = flags(); return f == FLAG_CAPTURE || f >= FLAG_CAP_PROMO_N; }
    [[nodiscard]] bool is_promotion() const { return flags() >= FLAG_PROMO_N; }
    [[nodiscard]] bool is_castle()    const { uint32_t f = flags(); return f == FLAG_CASTLE_K || f == FLAG_CASTLE_Q; }
    [[nodiscard]] bool is_en_passant() const { return flags() == FLAG_EN_PASSANT; }

    [[nodiscard]] PieceType promotion_piece() const {
        // 0x8/0xC=N, 0x9/0xD=B, 0xA/0xE=R, 0xB/0xF=Q — lower 2 bits distinguish piece
        switch (flags() & 0x3) {
            case 0: return KNIGHT;
            case 1: return BISHOP;
            case 2: return ROOK;
            case 3: return QUEEN;
            default: return PIECE_TYPE_NONE;
        }
    }

    [[nodiscard]] bool is_null()  const { return data == 0; }
    [[nodiscard]] bool is_valid() const { return !is_null(); }

    bool operator==(Move o) const { return data == o.data; }
    bool operator!=(Move o) const { return data != o.data; }
};

constexpr Move NULL_MOVE{};

// Convenience constructors

constexpr Square make_square(File f, Rank r) {
    return static_cast<Square>(r * 8 + f);
}
constexpr File   file_of(Square s) { return static_cast<File>(s & 7); }
constexpr Rank   rank_of(Square s) { return static_cast<Rank>(s >> 3); }
constexpr Color  flip(Color c)     { return static_cast<Color>(c ^ 1); }

constexpr Piece  make_piece(Color c, PieceType pt) {
    return static_cast<Piece>(c * 6 + pt);
}
constexpr Color     color_of(Piece p)     { return static_cast<Color>(p / 6); }
constexpr PieceType type_of(Piece p)      { return static_cast<PieceType>(p % 6); }

// Relative ranks: rank from a given color's perspective
constexpr Rank relative_rank(Color c, Rank r) {
    return c == WHITE ? r : static_cast<Rank>(RANK_8 - r);
}

// Material values in centipawns (used by classical eval + MVV-LVA)
constexpr int PIECE_VALUE[7] = { 100, 320, 330, 500, 900, 20000, 0 };
