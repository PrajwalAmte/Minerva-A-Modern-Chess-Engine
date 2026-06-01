// tools/explain.cpp
//
// Usage:  ./explain [--nnue <path>] [FEN tokens...]
//   Omitting FEN uses the starting position.
//   Omitting --nnue falls back to classical evaluation.
//
// Prints a full EvalBreakdown showing how each component contributes to the
// final score.

#include "board/position.h"
#include "eval/eval.h"
#include "nnue/nnue.h"
#include "movegen/magic.h"
#include "core/zobrist.h"

#include <cstdio>
#include <cstring>
#include <string>

static void print_row(const char* label, int score) {
    std::printf("  %-22s %+6d cp\n", label, score);
}

static void explain(const Position& pos) {
    EvalBreakdown bd = Eval::evaluate(pos);

    std::puts("Evaluation breakdown (side-to-move perspective)");
    print_row("Material",       bd.material);
    print_row("PST",            bd.pst);
    print_row("Pawn structure", bd.pawn_struct);
    print_row("Mobility",       bd.mobility);
    print_row("King safety",    bd.king_safety);
    print_row("Bishop pair",    bd.bishop_pair);
    print_row("Rook files",     bd.rook_files);
    print_row("Outposts",       bd.outposts);

    const int classical = bd.material + bd.pst + bd.pawn_struct + bd.mobility
                        + bd.king_safety + bd.bishop_pair + bd.rook_files + bd.outposts;
    print_row("Classical total", classical);

    if (nnue_loaded()) {
        print_row("NNUE",          bd.nnue);
        print_row("TOTAL (NNUE)",  bd.total);
    } else {
        print_row("TOTAL",         bd.total);
        std::puts("  [NNUE not active — pass --nnue <weights.bin> to enable]");
    }
    std::puts("");
}

int main(int argc, char* argv[]) {
    Zobrist::init();
    Magics::init();

    std::string fen_str;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--nnue") == 0 && i + 1 < argc) {
            if (!nnue_load(argv[++i]))
                std::fprintf(stderr, "warning: NNUE load failed\n");
        } else {
            if (!fen_str.empty()) fen_str += ' ';
            fen_str += argv[i];
        }
    }

    Position pos;
    StateInfo si;
    if (fen_str.empty())
        pos.set_startpos(si);
    else
        pos.set(fen_str, si);

    std::printf("FEN: %s\n\n", pos.to_fen().c_str());
    explain(pos);

    nnue_free();
    return 0;
}
