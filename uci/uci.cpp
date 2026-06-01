#include "board/position.h"
#include "movegen/movegen.h"
#include "movegen/magic.h"
#include "core/zobrist.h"
#include "search/search.h"
#include "nnue/nnue.h"
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

static void uci_loop() {
    Position pos;
    StateInfo states[1024];
    int si_idx = 0;

    pos.set_startpos(states[si_idx]);

    TranspositionTable tt(64);   // 64 MB transposition table
    Searcher           searcher(tt);
    std::thread        search_thread;

    std::string line, token;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        ss >> token;

        if (token == "uci") {
            std::cout << "id name Minerva\n";
            std::cout << "id author Minerva Project\n";
            std::cout << "option name Hash type spin default 64 min 1 max 2048\n";
            std::cout << "option name NNUEFile type string default <empty>\n";
            std::cout << "uciok\n";

        } else if (token == "isready") {
            std::cout << "readyok\n";

        } else if (token == "ucinewgame") {
            si_idx = 0;
            pos.set_startpos(states[si_idx]);
            tt.clear();

        } else if (token == "position") {
            si_idx = 0;
            ss >> token;
            if (token == "startpos") {
                pos.set_startpos(states[si_idx]);
                ss >> token;  // optionally "moves"
            } else if (token == "fen") {
                std::string fen;
                while (ss >> token && token != "moves")
                    fen += token + ' ';
                pos.set(fen, states[si_idx]);
            }

            // Apply move list
            if (token == "moves") {
                while (ss >> token) {
                    // Parse UCI move string (e.g. e2e4, e7e8q)
                    Square from = make_square(static_cast<File>(token[0] - 'a'),
                                             static_cast<Rank>(token[1] - '1'));
                    Square to   = make_square(static_cast<File>(token[2] - 'a'),
                                             static_cast<Rank>(token[3] - '1'));
                    MoveFlag flag = FLAG_QUIET;

                    // Determine flag by looking at board state
                    Piece moving  = pos.piece_on(from);
                    Piece captured_p = pos.piece_on(to);

                    bool is_cap  = captured_p != NO_PIECE;
                    bool is_promo = token.size() == 5;

                    if (is_promo) {
                        char pc = token[4];
                        if (is_cap) {
                            switch (pc) {
                                case 'q': flag = FLAG_CAP_PROMO_Q; break;
                                case 'r': flag = FLAG_CAP_PROMO_R; break;
                                case 'b': flag = FLAG_CAP_PROMO_B; break;
                                default:  flag = FLAG_CAP_PROMO_N; break;
                            }
                        } else {
                            switch (pc) {
                                case 'q': flag = FLAG_PROMO_Q; break;
                                case 'r': flag = FLAG_PROMO_R; break;
                                case 'b': flag = FLAG_PROMO_B; break;
                                default:  flag = FLAG_PROMO_N; break;
                            }
                        }
                    } else if (type_of(moving) == KING && std::abs(file_of(from) - file_of(to)) == 2) {
                        flag = (file_of(to) == FILE_G) ? FLAG_CASTLE_K : FLAG_CASTLE_Q;
                    } else if (type_of(moving) == PAWN && to == pos.ep_square()) {
                        flag = FLAG_EN_PASSANT;
                    } else if (type_of(moving) == PAWN &&
                               std::abs(rank_of(to) - rank_of(from)) == 2) {
                        flag = FLAG_DOUBLE_PUSH;
                    } else if (is_cap) {
                        flag = FLAG_CAPTURE;
                    }

                    ++si_idx;
                    pos.make_move(Move::make(from, to, flag), states[si_idx]);
                }
            }

        } else if (token == "go") {
            // Stop any running search first
            searcher.stop();
            if (search_thread.joinable()) search_thread.join();

            SearchLimits limits;

            while (ss >> token) {
                if      (token == "depth")    ss >> limits.depth;
                else if (token == "movetime") ss >> limits.movetime;
                else if (token == "wtime")    ss >> limits.wtime;
                else if (token == "btime")    ss >> limits.btime;
                else if (token == "winc")     ss >> limits.winc;
                else if (token == "binc")     ss >> limits.binc;
                else if (token == "movestogo")ss >> limits.movestogo;
                else if (token == "infinite") limits.infinite = true;
                else if (token == "perft") {
                    // Keep perft mode inside uci for convenience
                    int d = 1;
                    ss >> d;
                    // Generate from current pos
                    std::function<uint64_t(Position&, int)> perft_fn;
                    perft_fn = [&](Position& p, int depth) -> uint64_t {
                        if (depth == 0) return 1;
                        MoveList ml;
                        generate_legal(p, ml);
                        if (depth == 1) return ml.size;
                        uint64_t cnt = 0;
                        StateInfo si;
                        for (int i = 0; i < ml.size; ++i) {
                            p.make_move(ml.moves[i], si);
                            cnt += perft_fn(p, depth - 1);
                            p.undo_move(ml.moves[i]);
                        }
                        return cnt;
                    };
                    uint64_t count = perft_fn(pos, d);
                    std::cout << "\nNodes searched: " << count << "\n";
                    goto next_command;
                }
            }

            // Launch search in a background thread so the UCI loop stays
            // responsive to "stop" commands.
            {
                Position pos_copy = pos;   // capture by value
                search_thread = std::thread([pos_copy, limits, &searcher, &tt]() mutable {
                    SearchResult result = searcher.search(pos_copy, limits);
                    std::cout << "bestmove " << move_to_uci(result.best_move) << "\n";
                    std::cout.flush();
                });
            }

        } else if (token == "setoption") {
            std::string name, value;
            ss >> token;  // "name"
            ss >> name;
            if (ss >> token && token == "value") ss >> value;

            if (name == "Hash") {
                int mb = std::stoi(value);
                tt = TranspositionTable(mb);
            } else if (name == "NNUEFile") {
                if (value.empty() || value == "<empty>") {
                    nnue_free();
                } else if (!nnue_load(value)) {
                    std::cout << "info string NNUE load failed: " << value << "\n";
                } else {
                    std::cout << "info string NNUE loaded: " << value << "\n";
                }
            }

        } else if (token == "stop") {
            searcher.stop();
            if (search_thread.joinable()) search_thread.join();

        } else if (token == "d") {
            std::cout << pos.to_string();

        } else if (token == "quit") {
            searcher.stop();
            if (search_thread.joinable()) search_thread.join();
            break;
        }

        next_command:
        std::cout.flush();
    }
}

int main() {
    Zobrist::init();
    Magics::init();
    uci_loop();
    return 0;
}
