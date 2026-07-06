#pragma once

#include "board/position.h"
#include "eval/eval.h"
#include "movegen/movegen.h"
#include <cstdint>
#include <atomic>
#include <cmath>
#include <memory>
#include <string>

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

struct TTEntry {
    uint32_t key16 = 0;   // upper 32 bits of Zobrist key (collision guard)
    int16_t  score = 0;
    int16_t  eval  = 0;   // static eval cached for the node
    Move     move  = NULL_MOVE;
    uint8_t  depth = 0;
    uint8_t  gen   = 0;   // search generation when stored
    TTFlag   flag  = TT_NONE;
    uint8_t  pad   = 0;
};
static_assert(sizeof(TTEntry) == 16, "TTEntry must be 16 bytes");

// Each TT slot holds two entries (depth-preferred + always-replace).
struct TTSlot {
    TTEntry e[2];
};

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 64);
    ~TranspositionTable();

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
    uint8_t  gen_;     // current generation (wraps at 255)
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
};

//  Search result 

struct SearchResult {
    Move best_move = NULL_MOVE;
    int  score     = 0;
    int  depth     = 0;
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
    void stop() { stop_.store(true, std::memory_order_relaxed); }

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
    void sort_moves(const Position& pos, MoveList& list, Move tt_move,
                    Move counter, int ply) const;

    // Repetition: count how many times the current hash has appeared on
    // the StateInfo chain (at least 1 = current position).
    static int repetition_count(const Position& pos);

    // Score adjustments for mate-distance TT storage
    static int score_to_tt(int score, int ply);
    static int score_from_tt(int score, int ply);

    // Time
    bool should_stop() const;
    static int64_t now_ms();

    // Internal state
    TranspositionTable& tt_;
    std::atomic<bool>   stop_{false};
    uint64_t            nodes_{0};
    int64_t             start_ms_{0};
    int64_t             time_limit_ms_{0};

    // Profiling counters (for performance analysis)
    uint64_t            tt_hits_{0};
    uint64_t            tt_misses_{0};
    uint64_t            qsearch_nodes_{0};
    uint64_t            beta_cutoffs_{0};
    uint64_t            first_move_cutoffs_{0};

    // Move played at each ply — used to look up countermoves
    Move move_stack_[MAX_PLY]{};

    // Excluded move for singular extension verification
    Move excluded_move_{};

    // Two killer slots per ply
    Move killers_[MAX_PLY][2]{};

    // Countermove table: indexed by [piece-1][to] — the reply to the previous move
    Move countermove_[12][64]{};

    // History and counter-history (butterfly boards: [from][to])
    int history_[2][64][64]{};            // [color][from][to]
    int capture_history_[12][64][6]{};    // [piece][to][captured_type]

    // Search stack (heap-allocated for thread safety with many threads)
    std::unique_ptr<StateInfo[]> si_stack_;

    // Precomputed LMR reduction table: reductions_[depth][move_index]
    static int reductions_[64][64];
    static bool lmr_table_initialized_;
    static void init_lmr_table();
};

//  Move-to-string helper 
std::string move_to_uci(Move m);
