#include "board/position.h"
#include "movegen/movegen.h"
#include "movegen/magic.h"
#include "core/zobrist.h"
#include "search/search.h"
#include "search/book.h"
#include "search/syzygy.h"
#include "search/personality.h"
#include "nnue/nnue.h"
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <memory>
#include <atomic>

// Global UCI options
static int g_num_threads = 1;

// Worker thread structure for Lazy SMP
struct WorkerThread {
    std::thread thread;
    std::unique_ptr<Searcher> searcher;
    SearchResult result;
};

static void uci_loop() {
    Position pos;
    StateInfo states[1024];
    int si_idx = 0;

    pos.set_startpos(states[si_idx]);

    TranspositionTable tt(64);   // 64 MB transposition table
    std::vector<WorkerThread> workers;
    std::atomic<bool> search_active{false};

    std::string line, token;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        ss >> token;

        if (token == "uci") {
            std::cout << "id name Minerva\n";
            std::cout << "id author Minerva Project\n";
            std::cout << "option name Hash type spin default 64 min 1 max 2048\n";
            std::cout << "option name Threads type spin default 1 min 1 max 64\n";
            std::cout << "option name NNUEFile type string default <empty>\n";
            std::cout << "option name OwnBook type check default true\n";
            std::cout << "option name BookFile type string default <empty>\n";
            std::cout << "option name SyzygyPath type string default <empty>\n";
            std::cout << "option name SyzygyProbeDepth type spin default 1 min 1 max 100\n";
            std::cout << "option name SyzygyProbeLimit type spin default 7 min 0 max 7\n";
            std::cout << "option name Personality type combo default Default var Default var Aggressive var Positional var Defensive\n";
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
            search_active.store(false);
            for (auto& worker : workers) {
                if (worker.searcher) worker.searcher->stop();
                if (worker.thread.joinable()) worker.thread.join();
            }
            workers.clear();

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

            // Check opening book first
            if (Book::g_use_own_book) {
                Move book_move = Book::g_book.probe(pos, true);
                if (book_move.is_valid()) {
                    std::cout << "bestmove " << move_to_uci(book_move) << "\n";
                    std::cout.flush();
                    goto next_command;
                }
            }

            // Launch multiple worker threads (Lazy SMP)
            search_active.store(true);
            workers.resize(g_num_threads);
            
            for (int i = 0; i < g_num_threads; ++i) {
                workers[i].searcher = std::make_unique<Searcher>(tt);
                Position pos_copy = pos;   // capture by value
                
                workers[i].thread = std::thread([i, pos_copy, limits, &workers]() mutable {
                    workers[i].result = workers[i].searcher->search(pos_copy, limits);
                    
                    // Only thread 0 prints the bestmove
                    if (i == 0) {
                        std::cout << "bestmove " << move_to_uci(workers[0].result.best_move) << "\n";
                        std::cout.flush();
                    }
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
            } else if (name == "Threads") {
                g_num_threads = std::max(1, std::min(64, std::stoi(value)));
            } else if (name == "NNUEFile") {
                if (value.empty() || value == "<empty>") {
                    nnue_free();
                } else if (!nnue_load(value)) {
                    std::cout << "info string NNUE load failed: " << value << "\n";
                } else {
                    std::cout << "info string NNUE loaded: " << value << "\n";
                }
            } else if (name == "OwnBook") {
                Book::g_use_own_book = (value == "true");
            } else if (name == "BookFile") {
                Book::g_book_file = value;
                if (!value.empty() && value != "<empty>") {
                    if (Book::g_book.load(value)) {
                        std::cout << "info string Book loaded: " << value << "\n";
                    } else {
                        std::cout << "info string Book load failed: " << value << "\n";
                    }
                } else {
                    Book::g_book.close();
                }
            } else if (name == "SyzygyPath") {
                if (!value.empty() && value != "<empty>") {
                    if (Syzygy::init(value)) {
                        std::cout << "info string Syzygy initialized: " << value << "\n";
                    } else {
                        std::cout << "info string Syzygy init failed: " << value << "\n";
                    }
                } else {
                    Syzygy::close();
                }
            } else if (name == "SyzygyProbeDepth") {
                Syzygy::g_probe_depth = std::stoi(value);
            } else if (name == "SyzygyProbeLimit") {
                Syzygy::g_probe_limit = std::max(0, std::min(7, std::stoi(value)));
            } else if (name == "Personality") {
                if (Personality::load_profile_by_name(value)) {
                    std::cout << "info string Personality set to: " << Personality::get_current_profile_name() << "\n";
                } else {
                    std::cout << "info string Unknown personality: " << value << "\n";
                }
            }

        } else if (token == "stop") {
            search_active.store(false);
            for (auto& worker : workers) {
                if (worker.searcher) worker.searcher->stop();
                if (worker.thread.joinable()) worker.thread.join();
            }

        } else if (token == "d") {
            std::cout << pos.to_string();

        } else if (token == "quit") {
            search_active.store(false);
            for (auto& worker : workers) {
                if (worker.searcher) worker.searcher->stop();
                if (worker.thread.joinable()) worker.thread.join();
            }
            break;
        }

        next_command:
        std::cout.flush();
    }
}

int main() {
    Zobrist::init();
    Magics::init();
    Personality::init();
    uci_loop();
    return 0;
}
