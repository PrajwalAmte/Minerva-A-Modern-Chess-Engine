#include "board/position.h"
#include "movegen/movegen.h"
#include "movegen/magic.h"
#include "core/zobrist.h"
#include "search/search.h"
#include "search/book.h"
#include "search/syzygy.h"
#include "search/personality.h"
#include "nnue/nnue.h"
#include <algorithm>
#include "eval/eval.h"
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <pthread.h>
#include <thread>
#include <vector>
#include <memory>
#include <atomic>
#include <deque>

// Global UCI options
static int  g_num_threads = 1;
static int  g_multipv     = 1;
static int  g_skill       = 20;     // 20 = full strength; lower = human-like
static int  g_overhead    = 30;     // ms
static bool g_explain     = false;  // print "why this move"
static bool g_own_book    = false;
static Book g_book;

static void print_explain(const Position& pos) {
    std::cout << "info string " << "FEN " << pos.to_fen() << "\n";
    EvalBreakdown bd = Eval::evaluate(pos);
    std::cout << "info string network " << bd.network << " cp, style " << bd.style
              << " cp, total " << bd.total << " cp (stm)\n";
    std::cout << "info string facts: material " << bd.material << " pawns " << bd.pawn_struct
              << " mobility " << bd.mobility << " king " << bd.king_safety
              << " bishop-pair " << bd.bishop_pair << " rooks " << bd.rook_files
              << " outposts " << bd.outposts << "\n";
    std::istringstream hm(nnue_heatmap(pos));
    std::string l;
    while (std::getline(hm, l)) std::cout << "info string " << l << "\n";
}

// Numeric search constants, exposed so scripts/spsa.py can tune them.
struct TuneOption { const char* name; int SearchParams::* field; int min, max; };
static const TuneOption TUNE_OPTIONS[] = {
    {"NullMoveMinDepth",  &SearchParams::null_move_min_depth,     1,    8},
    {"NullMoveR",         &SearchParams::null_move_base_R,        1,    6},
    {"LMRBase",           &SearchParams::lmr_base,                0,  200},
    {"LMRDivisor",        &SearchParams::lmr_divisor,           100,  500},
    {"FutilityScale",     &SearchParams::futility_margin_per_ply, 30,  250},
    {"RazorMargin",       &SearchParams::razor_margin,          100,  800},
    {"ProbCutMargin",     &SearchParams::probcut_margin,         50,  500},
    {"SingularMargin",    &SearchParams::singular_margin,         0,    8},
    {"DeltaMargin",       &SearchParams::delta_margin,            0,  600},
    {"LMPBase",           &SearchParams::lmp_base,                1,   10},
    {"SEEQuietMargin",    &SearchParams::see_quiet_margin,     -200,    0},
    {"AspirationWindow",  &SearchParams::aspiration_window_init,  5,  100},
};

// Personality style, in percent of each positional term added to the network's
// score.  Selecting a Personality sets these; setting one afterwards overrides it.
struct StyleOption { const char* name; int StyleWeights::* field; };
static const StyleOption STYLE_OPTIONS[] = {
    {"StyleMaterial",   &StyleWeights::material},
    {"StylePawns",      &StyleWeights::pawn_struct},
    {"StyleMobility",   &StyleWeights::mobility},
    {"StyleKingSafety", &StyleWeights::king_safety},
    {"StyleOutposts",   &StyleWeights::outposts},
};

// Search threads need a deep stack (recursion + per-node move lists + StateInfo
// with the NNUE accumulator); the default secondary-thread stack on macOS is
// only 512 KB.  Minimal pthread wrapper with a 16 MB stack.
class BigThread {
public:
    BigThread() = default;
    BigThread(const BigThread&) = delete;
    BigThread& operator=(BigThread&& o) noexcept {
        if (this != &o) { fn_ = std::move(o.fn_); t_ = o.t_; joinable_ = o.joinable_; o.joinable_ = false; }
        return *this;
    }
    BigThread(BigThread&& o) noexcept { *this = std::move(o); }
    ~BigThread() { if (joinable_) join(); }

    template <typename F> void start(F&& f) {
        fn_ = std::make_unique<std::function<void()>>(std::forward<F>(f));
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 16u * 1024 * 1024);
        pthread_create(&t_, &attr,
            [](void* p) -> void* { (*static_cast<std::function<void()>*>(p))(); return nullptr; },
            fn_.get());
        pthread_attr_destroy(&attr);
        joinable_ = true;
    }
    bool joinable() const { return joinable_; }
    void join() { if (joinable_) { pthread_join(t_, nullptr); joinable_ = false; } }

private:
    std::unique_ptr<std::function<void()>> fn_;
    pthread_t t_{};
    bool joinable_ = false;
};

// Worker thread structure for Lazy SMP
struct WorkerThread {
    BigThread thread;
    std::unique_ptr<Searcher> searcher;
    SearchResult result;
};


// ── bench: fixed-depth search over a suite of positions ──────────────────────
// Prints a node-count signature. A search-affecting change alters the node
// total; a pure speed-up leaves it identical. Single thread, no book,
// TT cleared per position so results are deterministic.
static const char* BENCH_FENS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "2rq1rk1/pp1bppbp/3p1np1/8/3NP3/1BN1BP2/PPPQ2PP/2KR3R b - - 3 12",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R b KQ - 0 9",
    "8/8/4k3/8/2p5/2P5/3K4/8 w - - 0 1",
    "8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 1",
    "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    "8/8/1p6/p1p5/P1P5/1P6/3k4/5K2 b - - 0 1",
    "1k6/1b6/8/8/7R/8/8/4K2R b K - 0 1",
    "r1b2rk1/2q1bppp/p2p1n2/np2p3/3PP3/1BN1BN2/PPQ2PPP/R4RK1 w - - 0 12",
    "3r1rk1/1p3pp1/p1p1b2p/4p3/1P2P3/P1N1BP2/2P3PP/3R1RK1 w - - 0 20",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "r2q1rk1/ppp2ppp/2n1bn2/3pp3/1b1PP3/2NB1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
    "2kr3r/ppp2ppp/2n1b3/3q4/3P4/2N2N2/PPP2PPP/R2QR1K1 w - - 0 12",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 0 5",
};

static void run_bench(int depth, int hash_mb) {
    TranspositionTable tt(hash_mb);
    uint64_t total_nodes = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const char* fen : BENCH_FENS) {
        StateInfo st;
        Position pos;
        pos.set(fen, st);
        tt.clear();
        Searcher s(tt);
        s.set_silent(true);
        nnue_prepare_root(pos);
        SearchLimits lim;
        lim.depth = depth;
        s.search(pos, lim);
        total_nodes += s.nodes();
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0).count();
    std::cout << total_nodes << " nodes " << (ms > 0 ? total_nodes * 1000 / ms : total_nodes)
              << " nps\n";
    std::cout.flush();
}

static void uci_loop() {
    Position pos;
    // One StateInfo per game move.  A deque never moves its elements, so the
    // prev pointers stay valid however long the game gets.
    std::deque<StateInfo> states(1);
    pos.set_startpos(states.back());

    TranspositionTable tt(64);   // 64 MB transposition table
    std::vector<WorkerThread> workers;

    // Every command that changes state the search reads must call this first.
    auto stop_search = [&workers] {
        for (auto& w : workers)
            if (w.searcher) w.searcher->stop();
        for (auto& w : workers)
            if (w.thread.joinable()) w.thread.join();
        workers.clear();
    };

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
            std::cout << "option name OwnBook type check default false\n";
            std::cout << "option name BookFile type string default <empty>\n";
            std::cout << "option name SyzygyPath type string default <empty>\n";
            std::cout << "option name SyzygyProbeLimit type spin default 7 min 0 max 7\n";
            std::cout << "option name MultiPV type spin default 1 min 1 max 8\n";
            std::cout << "option name Skill type spin default 20 min 0 max 20\n";
            std::cout << "option name MoveOverhead type spin default 30 min 0 max 5000\n";
            std::cout << "option name Contempt type spin default 0 min -100 max 100\n";
            std::cout << "option name ExplainMove type check default false\n";
            std::cout << "option name Personality type combo default Default var Default var Aggressive var Positional var Defensive\n";
            std::cout << "option name NullMove type spin default 1 min 0 max 1\n";
            std::cout << "option name Razoring type spin default 1 min 0 max 1\n";
            std::cout << "option name ReverseFutility type spin default 1 min 0 max 1\n";
            std::cout << "option name ProbCut type spin default 1 min 0 max 1\n";
            std::cout << "option name SingularExt type spin default 1 min 0 max 1\n";
            std::cout << "option name IID type spin default 1 min 0 max 1\n";
            std::cout << "option name LMR type spin default 1 min 0 max 1\n";
            std::cout << "option name LMP type spin default 1 min 0 max 1\n";
            std::cout << "option name SEEPruning type spin default 1 min 0 max 1\n";
            for (const TuneOption& t : TUNE_OPTIONS)
                std::cout << "option name " << t.name << " type spin default "
                          << g_search_params.*t.field << " min " << t.min << " max " << t.max << "\n";
            for (const StyleOption& o : STYLE_OPTIONS)
                std::cout << "option name " << o.name << " type spin default 0 min -100 max 300\n";
            std::cout << "uciok\n";

        } else if (token == "isready") {
            std::cout << "readyok\n";

        } else if (token == "ucinewgame") {
            stop_search();
            states.assign(1, StateInfo{});
            pos.set_startpos(states.back());
            tt.clear();

        } else if (token == "position") {
            stop_search();
            states.assign(1, StateInfo{});
            ss >> token;
            if (token == "startpos") {
                pos.set_startpos(states.back());
                ss >> token;  // optionally "moves"
            } else if (token == "fen") {
                std::string fen;
                while (ss >> token && token != "moves")
                    fen += token + ' ';
                pos.set(fen, states.back());
            }

            // Apply the move list, accepting only legal moves.
            if (token == "moves") {
                while (ss >> token) {
                    MoveList legal;
                    generate_legal(pos, legal);
                    Move move = NULL_MOVE;
                    for (Move m : legal)
                        if (move_to_uci(m) == token) { move = m; break; }
                    if (!move.is_valid()) {
                        std::cout << "info string illegal move ignored: " << token << "\n";
                        break;
                    }
                    states.emplace_back();
                    pos.make_move(move, states.back());
                }
            }

        } else if (token == "go") {
            // Stop any running search first
            stop_search();

            SearchLimits limits;

            while (ss >> token) {
                if      (token == "depth")    ss >> limits.depth;
                else if (token == "movetime") ss >> limits.movetime;
                else if (token == "wtime")    ss >> limits.wtime;
                else if (token == "btime")    ss >> limits.btime;
                else if (token == "winc")     ss >> limits.winc;
                else if (token == "binc")     ss >> limits.binc;
                else if (token == "movestogo")ss >> limits.movestogo;
                else if (token == "nodes")    { unsigned long long n = 0; ss >> n; limits.nodes = n; }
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

            limits.move_overhead = g_overhead;
            limits.explain       = g_explain;
            limits.multipv       = g_multipv;
            if (g_skill < 20) {
                // Human-like levels: sample among near-best moves (needs >= 4
                // lines) at a temperature that grows as Skill drops, and
                // cap the search depth.
                limits.multipv     = std::max(g_multipv, 4);
                limits.temperature = (20 - g_skill) * 10 + 20;
                if (!limits.infinite) limits.depth = std::min(limits.depth, 3 + g_skill);
            }

            // Book and tablebase moves are played without searching, except in
            // analysis (infinite / MultiPV).
            if (!limits.infinite && limits.multipv == 1) {
                if (g_own_book) {
                    const Move m = g_book.probe(pos);
                    if (m.is_valid()) {
                        std::cout << "info string book move\n";
                        std::cout << "bestmove " << move_to_uci(m) << "\n";
                        goto next_command;
                    }
                }
                int wdl = 0;
                const Move m = Syzygy::probe_root(pos, wdl);
                if (m.is_valid()) {
                    std::cout << "info depth 1 score cp " << wdl * Syzygy::WIN_SCORE
                              << " tbhits 1 pv " << move_to_uci(m) << "\n";
                    std::cout << "bestmove " << move_to_uci(m) << "\n";
                    goto next_command;
                }
            }

            // Build the root NNUE accumulator once, before threads share the
            // root StateInfo (they only read it afterwards).
            nnue_prepare_root(pos);

            // Launch multiple worker threads (Lazy SMP)
            workers.resize(g_num_threads);
            
            for (int i = 0; i < g_num_threads; ++i) {
                workers[i].searcher = std::make_unique<Searcher>(tt);
                Position pos_copy = pos;   // capture by value
                
                // Only thread 0 prints info/bestmove; helpers search silently.
                workers[i].searcher->set_silent(i != 0);
                workers[i].searcher->set_helper(i != 0);

                workers[i].thread.start([i, pos_copy, limits, &workers]() mutable {
                    workers[i].result = workers[i].searcher->search(pos_copy, limits);

                    if (i == 0) {
                        // "go infinite" must not report before "stop".
                        while (limits.infinite && !workers[0].searcher->stop_requested())
                            std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        // Main thread finished: stop the helpers, then report.
                        for (auto& w : workers)
                            if (w.searcher) w.searcher->stop();
                        std::cout << "bestmove " << move_to_uci(workers[0].result.best_move) << "\n";
                        std::cout.flush();
                    }
                });
            }

        } else if (token == "setoption") {
            stop_search();
            // "setoption name <words...> value <rest of line>": names and
            // values may contain spaces (e.g. file paths).
            std::string name, value;
            ss >> token;  // "name"
            while (ss >> token && token != "value")
                name += (name.empty() ? "" : " ") + token;
            if (token == "value") {
                std::getline(ss, value);
                size_t b = value.find_first_not_of(" \t\r");
                size_t e = value.find_last_not_of(" \t\r");
                value = (b == std::string::npos) ? "" : value.substr(b, e - b + 1);
            }

            if (name == "Hash") {
                try { tt.resize(std::max(1, std::min(2048, std::stoi(value)))); }
                catch (...) { std::cout << "info string invalid Hash value\n"; }
            } else if (name == "Threads") {
                g_num_threads = std::max(1, std::min(64, std::atoi(value.c_str())));
            } else if (name == "NNUEFile") {
                // Cached accumulators belong to the previous network.
                for (StateInfo& st : states) st.acc_computed[0] = st.acc_computed[1] = false;
                if (value.empty() || value == "<empty>") {
                    nnue_use_builtin();
                } else if (!nnue_load(value)) {
                    std::cout << "info string NNUE load failed: " << value << "\n";
                } else {
                    std::cout << "info string NNUE loaded: " << value << "\n";
                }
            } else if (name == "OwnBook") {
                g_own_book = (value == "true");
            } else if (name == "BookFile") {
                if (value.empty() || value == "<empty>") g_book.clear();
                else if (!g_book.load(value))
                    std::cout << "info string book load failed: " << value << "\n";
            } else if (name == "SyzygyPath") {
                if (value.empty() || value == "<empty>") Syzygy::close();
                else if (Syzygy::init(value))
                    std::cout << "info string tablebases up to " << Syzygy::max_pieces() << " pieces\n";
                else
                    std::cout << "info string no tablebases found in: " << value << "\n";
                tt.clear();   // stored scores may predate the tables
            } else if (name == "SyzygyProbeLimit") {
                Syzygy::set_limit(std::max(0, std::min(7, std::atoi(value.c_str()))));
            } else if (name == "NullMove") {
                g_search_params.use_null_move = std::atoi(value.c_str()) != 0;
            } else if (name == "Razoring") {
                g_search_params.use_razoring = std::atoi(value.c_str()) != 0;
            } else if (name == "ReverseFutility") {
                g_search_params.use_reverse_futility = std::atoi(value.c_str()) != 0;
            } else if (name == "ProbCut") {
                g_search_params.use_probcut = std::atoi(value.c_str()) != 0;
            } else if (name == "SingularExt") {
                g_search_params.use_singular = std::atoi(value.c_str()) != 0;
            } else if (name == "IID") {
                g_search_params.use_iid = std::atoi(value.c_str()) != 0;
            } else if (name == "LMR") {
                g_search_params.use_lmr = std::atoi(value.c_str()) != 0;
            } else if (name == "LMP") {
                g_search_params.use_lmp = std::atoi(value.c_str()) != 0;
            } else if (name == "SEEPruning") {
                g_search_params.use_see_pruning = std::atoi(value.c_str()) != 0;
            } else if (name == "MultiPV") {
                g_multipv = std::max(1, std::min(8, std::atoi(value.c_str())));
            } else if (name == "Skill") {
                g_skill = std::max(0, std::min(20, std::atoi(value.c_str())));
            } else if (name == "MoveOverhead") {
                g_overhead = std::max(0, std::atoi(value.c_str()));
            } else if (name == "Contempt") {
                g_search_params.contempt = std::max(-100, std::min(100, std::atoi(value.c_str())));
            } else if (name == "ExplainMove") {
                g_explain = (value == "true");
            } else if (name == "Personality") {
                if (Personality::load_profile_by_name(value)) {
                    Searcher::rebuild_lmr_table();
                    std::cout << "info string Personality set to: " << Personality::get_current_profile_name() << "\n";
                } else {
                    std::cout << "info string Unknown personality: " << value << "\n";
                }
            } else {
                for (const StyleOption& o : STYLE_OPTIONS)
                    if (name == o.name)
                        g_style.*o.field = std::max(-100, std::min(300, std::atoi(value.c_str())));
                for (const TuneOption& t : TUNE_OPTIONS)
                    if (name == t.name) {
                        g_search_params.*t.field = std::max(t.min, std::min(t.max, std::atoi(value.c_str())));
                        Searcher::rebuild_lmr_table();
                    }
            }

        } else if (token == "stop") {
                stop_search();

        } else if (token == "explain") {
            print_explain(pos);

        } else if (token == "bench") {
            stop_search();
            int d = 10, h = 16;
            ss >> d >> h;
            std::string nn;
            std::getline(ss, nn);
            size_t b = nn.find_first_not_of(" \t\r");
            if (b != std::string::npos && !nnue_load(nn.substr(b, nn.find_last_not_of(" \t\r") - b + 1)))
                std::cout << "info string NNUE load failed\n";
            run_bench(d, h);

        } else if (token == "d") {
            std::cout << pos.to_string();

        } else if (token == "quit") {
                stop_search();
            break;
        }

        next_command:
        std::cout.flush();
    }
}

int main(int argc, char** argv) {
    Zobrist::init();
    Magics::init();
    Personality::init();
    if (argc > 1 && std::string(argv[1]) == "bench") {
        if (argc > 3 && !nnue_load(argv[3])) { std::cerr << "NNUE load failed\n"; return 1; }
        run_bench(argc > 2 ? std::atoi(argv[2]) : 10, 16);
        return 0;
    }
    uci_loop();
    return 0;
}
