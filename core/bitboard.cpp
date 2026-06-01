#include "core/bitboard.h"
#include <iostream>
#include <sstream>

std::string bb_to_string(Bitboard b) {
    std::ostringstream out;
    out << "\n";
    for (int r = 7; r >= 0; --r) {
        out << (r + 1) << "  ";
        for (int f = 0; f < 8; ++f) {
            out << (b & sq_bb(make_square(static_cast<File>(f), static_cast<Rank>(r))) ? '1' : '.') << ' ';
        }
        out << "\n";
    }
    out << "\n   a b c d e f g h\n";
    return out.str();
}

void bb_print(Bitboard b) {
    std::cout << bb_to_string(b);
}
