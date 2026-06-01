#include "board/position.h"
#include "movegen/movegen.h"
#include "movegen/magic.h"
#include "core/zobrist.h"
#include <iostream>
#include <iomanip>
#include <string>
#include <chrono>

// Perft — count leaf nodes at 'depth' from the given position.
//
// bulk_counting: at depth 1, return move count without making each move.
// This matches the standard perft convention used by testing suites.
static uint64_t perft(Position& pos, int depth) {
    if (depth == 0) return 1;

    MoveList list;
    generate_legal(pos, list);

    if (depth == 1) return static_cast<uint64_t>(list.size);

    uint64_t nodes = 0;
    StateInfo si;
    for (const Move m : list) {
        pos.make_move(m, si);
        nodes += perft(pos, depth - 1);
        pos.undo_move(m);
    }
    return nodes;
}

// Divide — perft with per-move breakdown (invaluable for debugging)
static void divide(Position& pos, int depth) {
    MoveList list;
    generate_legal(pos, list);

    uint64_t total = 0;
    StateInfo si;

    auto sq_name = [](Square s) -> std::string {
        return { static_cast<char>('a' + file_of(s)),
                 static_cast<char>('1' + rank_of(s)) };
    };
    auto move_name = [&](Move m) -> std::string {
        std::string result = sq_name(m.from()) + sq_name(m.to());
        if (m.is_promotion()) {
            const char promo_chars[] = "nbrq";
            // promotion_piece() returns KNIGHT=1,BISHOP=2,ROOK=3,QUEEN=4
            result += promo_chars[m.promotion_piece() - 1];
        }
        return result;
    };

    for (const Move m : list) {
        pos.make_move(m, si);
        uint64_t count = perft(pos, depth - 1);
        pos.undo_move(m);
        std::cout << move_name(m) << ": " << count << "\n";
        total += count;
    }
    std::cout << "\nTotal: " << total << "\n";
}

// Known perft reference values for the standard starting position
static const uint64_t STARTPOS_PERFT[8] = {
    1, 20, 400, 8902, 197281, 4865609, 119060324, 3195901860ULL
};

static void run_selftest() {
    Zobrist::init();
    Magics::init();

    Position pos;
    StateInfo si;
    pos.set_startpos(si);

    std::cout << "Perft self-test (startpos):\n";
    bool all_pass = true;
    for (int d = 1; d <= 6; ++d) {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t got = perft(pos, d);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        uint64_t expected = STARTPOS_PERFT[d];
        bool pass = (got == expected);
        all_pass &= pass;
        std::cout << "  depth " << d << ": " << std::setw(12) << got
                  << "  expected " << std::setw(12) << expected
                  << "  " << (pass ? "PASS" : "FAIL")
                  << "  (" << std::fixed << std::setprecision(1) << ms << " ms)\n";
    }
    std::cout << (all_pass ? "\nAll tests PASSED.\n" : "\nSome tests FAILED.\n");
}

// main
int main(int argc, char** argv) {
    Zobrist::init();
    Magics::init();

    std::string cmd = (argc > 1) ? argv[1] : "test";

    if (cmd == "test") {
        run_selftest();
        return 0;
    }

    // perft <fen|startpos> <depth>
    if (cmd == "perft" && argc >= 4) {
        Position pos;
        StateInfo si;
        std::string fen_or_start = argv[2];
        int depth = std::stoi(argv[3]);

        if (fen_or_start == "startpos") {
            pos.set_startpos(si);
        } else {
            // Remaining argv might be multiple FEN tokens — reassemble
            std::string fen;
            for (int i = 2; i < argc - 1; ++i) {
                if (i > 2) fen += ' ';
                fen += argv[i];
            }
            depth = std::stoi(argv[argc - 1]);
            pos.set(fen, si);
        }

        std::cout << pos.to_string() << "\n";
        auto t0 = std::chrono::steady_clock::now();
        uint64_t nodes = perft(pos, depth);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "Nodes: " << nodes << "  Time: " << ms << " ms\n";
        return 0;
    }

    // divide <fen|startpos> <depth>
    if (cmd == "divide" && argc >= 4) {
        Position pos;
        StateInfo si;
        int depth = std::stoi(argv[argc - 1]);

        if (std::string(argv[2]) == "startpos") {
            pos.set_startpos(si);
        } else {
            std::string fen;
            for (int i = 2; i < argc - 1; ++i) {
                if (i > 2) fen += ' ';
                fen += argv[i];
            }
            pos.set(fen, si);
        }
        divide(pos, depth);
        return 0;
    }

    std::cerr << "Usage:\n"
              << "  perft test\n"
              << "  perft perft startpos <depth>\n"
              << "  perft perft <fen> <depth>\n"
              << "  perft divide startpos <depth>\n"
              << "  perft divide <fen> <depth>\n";
    return 1;
}
