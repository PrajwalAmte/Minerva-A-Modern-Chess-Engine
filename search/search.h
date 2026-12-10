#pragma once

#include "board/position.h"
#include "eval/eval.h"
#include "movegen/movegen.h"
#include <cstdint>
#include <atomic>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

//  Transposition table 
//
// Two-bucket scheme: each index holds a "depth-preferred" bucket and an
// "always-replace" bucket.  On probe we check both; on store we prefer the
// deeper entry in bucket-0 and always write bucket-1.
// A generation counter (incremented each search) ages stale entries so they
// do not block fresh information.

enum TTFlag : uint8_t {
    TT_NONE  = 0,
    TT_EXACT = 1,   // score is exact
    TT_ALPHA = 2,   // upper bound  (failed low)
    TT_BETA  = 3,   // lower bound  (beta cutoff)
};

// Unpacked view of one entry, as returned by probe().
struct TTEntry {
    int16_t score = 0;
    int16_t eval  = 0;   // static eval cached for the node
    Move    move  = NULL_MOVE;
    uint8_t depth = 0;
    uint8_t gen   = 0;   // search generation when stored (6 bits)
    TTFlag  flag  = TT_NONE;
};

// Storage is shared by all search threads without locks.  Each entry is two
// words, check = key ^ data.  If two threads write the same entry at once the
// words no longer match any key, so a torn entry is simply a miss.
struct TTCell {
    std::atomic<uint64_t> check{0};
    std::atomic<uint64_t> data{0};
};
static_assert(sizeof(TTCell) == 16, "TTCell must be 16 bytes");

// Each TT slot holds two entries (depth-preferred + always-replace).
struct TTSlot {
    TTCell e[2];
};

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 64);
    ~TranspositionTable();

    // Owns raw memory: copying would double-free.
    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    // Reallocate to a new size (MB). No search may be running.
    void resize(size_t mb);

    void clear();
    void new_search();   // increments generation counter

    // Probe: returns true and fills *tte if a matching entry is found.
    bool probe(uint64_t key, TTEntry& tte) const;

    // Store: uses depth-preferred / always-replace replacement policy.
    void store(uint64_t key, int score, int eval, Move best, int depth, TTFlag flag);

    // Approximate fill rate in permille (0–1000) — useful for UCI hashfull.
    int hashfull() const;

private:
    TTSlot*  table_;
    size_t   slots_;   // number of TTSlots (power of two)
    std::atomic<uint8_t> gen_;   // current generation (6 bits are stored)
};

//  Search limits 

struct SearchLimits {
    int  depth       = 64;
    int  movetime    = 0;
    int  wtime       = 0;
    int  btime       = 0;
    int  winc        = 0;
    int  binc        = 0;
    int  movestogo   = 0;
    bool infinite    = false;

    uint64_t nodes   = 0;      // 0 = unlimited ("go nodes N")
    int  multipv     = 1;      // number of principal variations to search
    int  temperature = 0;      // cp; > 0 enables human-like softmax move choice
    int  move_overhead = 30;   // ms reserved per move for GUI/lag
    bool explain     = false;  // print a "why this move" info string
};

//  Search result 

struct SearchResult {
    Move best_move = NULL_MOVE;
    int  score     = 0;
    int  depth     = 0;
};

// One principal variation line (MultiPV).
struct PVLine {
    Move        move  = NULL_MOVE;
    int         score = 0;
    std::string pv;
};

//  Static exchange evaluation 
// Returns the material gain/loss of making a capture on 'to' with the piece
// on 'from', accounting for the full recapture sequence.  Positive = winning
// capture.
int see(const Position& pos, Move m);

//  Searcher 

class Searcher {
public:
    explicit Searcher(TranspositionTable& tt);

    SearchResult search(Position& pos, const SearchLimits& limits);

    // Rebuild the LMR table from g_search_params (call after a personality change,
    // while no search is running).
    static void rebuild_lmr_table();
    // Request from another thread.  Never cleared by search(), so a request that
    // arrives before the search thread has started is not lost.
    void stop() { abort_.store(true, std::memory_order_relaxed); }
    bool stop_requested() const { return abort_.load(std::memory_order_relaxed); }

    // Helper threads (Lazy SMP) search silently; only the main thread prints.
    void set_silent(bool s) { silent_ = s; }
    // Helpers do not advance the TT generation; the main thread does it once.
    void set_helper(bool h) { helper_ = h; }
    uint64_t nodes() const { return nodes_; }

private:
    static constexpr int MAX_PLY = 128;

    // Core search routines
    int alphabeta(Position& pos, int depth, int alpha, int beta,
                  int ply, StateInfo* si_stack, bool cut_node = false);
    int quiescence(Position& pos, int alpha, int beta,
                   int ply, StateInfo* si_stack);

    // Move ordering
    int  score_move(const Position& pos, Move m, Move tt_move,
                    Move counter, int ply) const;
    void score_moves(const Position& pos, const MoveList& list, int* scores,
                     Move tt_move, Move counter, int ply) const;
    static Move pick_move(MoveList& list, int* scores, int i);

    // Repetition: count how many times the current hash has appeared on
    // the StateInfo chain (at least 1 = current position).
    static int repetition_count(const Position& pos);

    // Score adjustments for mate-distance TT storage
    static int score_to_tt(int score, int ply);
    static int score_from_tt(int score, int ply);

    // Time
    bool should_stop() const;
    std::vector<Move> pv_moves(Position& pos, Move first, int max_len);
    std::string pv_string(Position& pos, Move first, int max_len);
    std::string explain_move(Position& pos, Move best);
    int  draw_score(int ply) const;
    bool root_excluded(Move m) const;
    Move choose_with_temperature(const std::vector<PVLine>& lines, int temperature);
    static int64_t now_ms();

    // Internal state
    TranspositionTable& tt_;
    mutable std::atomic<bool> stop_{false};    // a time or node limit was hit
    std::atomic<bool>         abort_{false};   // stop() was called
    bool                silent_{false};
    bool                helper_{false};
    bool                first_iteration_{false};
    uint64_t            nodes_{0};
    int64_t             start_ms_{0};
    int64_t             time_limit_ms_{0};

    // Move played at each ply — used to look up countermoves
    Move move_stack_[MAX_PLY]{};

    // MultiPV: root moves already used by earlier lines of this iteration
    Move root_excl_[8]{};
    int  root_excl_n_{0};
    Move root_best_{};
    uint64_t node_limit_{0};

    // Excluded move for singular extension verification
    Move excluded_move_{};

    // Two killer slots per ply
    Move killers_[MAX_PLY][2]{};

    // Countermove table: indexed by [piece-1][to] — the reply to the previous move
    Move countermove_[12][64]{};

    // History (butterfly boards)
    int history_[2][64][64]{};            // [color][from][to]

    // Search stack (heap-allocated for thread safety with many threads)
    std::unique_ptr<StateInfo[]> si_stack_;

    // Precomputed LMR reduction table: reductions_[depth][move_index]
    static int reductions_[64][64];
    static bool lmr_table_initialized_;
    static void init_lmr_table();
};

//  Move-to-string helper 
std::string move_to_uci(Move m);
