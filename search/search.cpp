#include "search/search.h"
#include "eval/eval.h"
#include "movegen/movegen.h"
#include "movegen/attacks.h"
#include "core/bitboard.h"
#include "nnue/nnue.h"
#include "search/search_params.h"

#include <algorithm>
#include "search/syzygy.h"
#include <chrono>
#include <iostream>
#include <random>
#include <sstream>
#include <iomanip>
#include <cstring>
#include <cmath>

//  TranspositionTable

TranspositionTable::TranspositionTable(size_t mb)
    : table_(nullptr), slots_(0), gen_(0)
{
    resize(mb);
}

void TranspositionTable::resize(size_t mb) {
    delete[] table_;
    table_ = nullptr;
    size_t bytes = std::max<size_t>(mb, 1) * 1024 * 1024;
    slots_ = 1;
    while ((slots_ * 2) * sizeof(TTSlot) <= bytes)
        slots_ *= 2;
    table_ = new TTSlot[slots_]();
    gen_ = 0;
}

TranspositionTable::~TranspositionTable() { delete[] table_; }

void TranspositionTable::clear() {
    for (size_t i = 0; i < slots_; ++i)
        for (TTCell& c : table_[i].e) {
            c.check.store(0, std::memory_order_relaxed);
            c.data.store(0, std::memory_order_relaxed);
        }
    gen_ = 0;
}

void TranspositionTable::new_search() { gen_.fetch_add(1, std::memory_order_relaxed); }

namespace {

// data layout: score 16 | eval 16 | move 16 | depth 8 | gen 6 | flag 2
uint64_t tt_pack(int score, int eval, Move move, int depth, uint8_t gen, TTFlag flag) {
    return  static_cast<uint64_t>(static_cast<uint16_t>(score))
         | (static_cast<uint64_t>(static_cast<uint16_t>(eval))      << 16)
         | (static_cast<uint64_t>(static_cast<uint16_t>(move.data)) << 32)
         | (static_cast<uint64_t>(static_cast<uint8_t>(depth))      << 48)
         | (static_cast<uint64_t>(gen & 0x3F)                       << 56)
         | (static_cast<uint64_t>(flag)                             << 62);
}

TTEntry tt_unpack(uint64_t d) {
    TTEntry e;
    e.score = static_cast<int16_t>(d);
    e.eval  = static_cast<int16_t>(d >> 16);
    e.move  = Move(static_cast<uint32_t>((d >> 32) & 0xFFFF));
    e.depth = static_cast<uint8_t>(d >> 48);
    e.gen   = static_cast<uint8_t>((d >> 56) & 0x3F);
    e.flag  = static_cast<TTFlag>(d >> 62);
    return e;
}

} // namespace

bool TranspositionTable::probe(uint64_t key, TTEntry& out) const {
    const TTSlot& slot = table_[key & (slots_ - 1)];
    for (const TTCell& c : slot.e) {
        const uint64_t data  = c.data.load(std::memory_order_relaxed);
        const uint64_t check = c.check.load(std::memory_order_relaxed);
        if (data != 0 && (check ^ data) == key) {
            out = tt_unpack(data);
            if (out.flag != TT_NONE) return true;
        }
    }
    return false;
}

void TranspositionTable::store(uint64_t key, int score, int eval,
                                Move best, int depth, TTFlag flag) {
    TTSlot& slot = table_[key & (slots_ - 1)];
    const uint8_t gen = gen_.load(std::memory_order_relaxed) & 0x3F;

    auto read = [](const TTCell& c, uint64_t& k) {
        const uint64_t d = c.data.load(std::memory_order_relaxed);
        k = c.check.load(std::memory_order_relaxed) ^ d;
        return d;
    };

    // Bucket-0: depth-preferred.  Bucket-1: always-replace.
    uint64_t k0 = 0;
    const uint64_t d0 = read(slot.e[0], k0);
    const TTEntry  b0 = tt_unpack(d0);
    const int idx = (b0.flag == TT_NONE || k0 == key || b0.gen != gen
                     || depth >= static_cast<int>(b0.depth)) ? 0 : 1;

    TTCell& cell = slot.e[idx];
    uint64_t old_key = 0;
    const uint64_t old_data = read(cell, old_key);
    const Move stored_move = best.is_valid() ? best
                           : (old_key == key ? tt_unpack(old_data).move : NULL_MOVE);

    const uint64_t data = tt_pack(score, eval, stored_move, std::min(depth, 255), gen, flag);
    cell.check.store(key ^ data, std::memory_order_relaxed);
    cell.data.store(data, std::memory_order_relaxed);
}

int TranspositionTable::hashfull() const {
    const uint8_t gen = gen_.load(std::memory_order_relaxed) & 0x3F;
    int filled = 0;
    const int sample = static_cast<int>(std::min(slots_, size_t(500)));
    for (int i = 0; i < sample; ++i)
        for (const TTCell& c : table_[i].e) {
            const TTEntry e = tt_unpack(c.data.load(std::memory_order_relaxed));
            if (e.flag != TT_NONE && e.gen == gen) ++filled;
        }
    return filled * 1000 / (sample * 2);
}

//  Utilities

std::string move_to_uci(Move m) {
    if (m.is_null()) return "(none)";
    auto sq_name = [](Square s) -> std::string {
        return { static_cast<char>('a' + file_of(s)),
                 static_cast<char>('1' + rank_of(s)) };
    };
    std::string s = sq_name(m.from()) + sq_name(m.to());
    if (m.is_promotion()) {
        const char pc[] = "nbrq";
        s += pc[m.promotion_piece() - KNIGHT];  // PieceType: KNIGHT=1 .. QUEEN=4
    }
    return s;
}

int64_t Searcher::now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(
        steady_clock::now().time_since_epoch()).count();
}

bool Searcher::should_stop() const {
    // Depth 1 always completes, so there is a searched move to report.
    if (first_iteration_) return false;
    if (stop_.load(std::memory_order_relaxed) || abort_.load(std::memory_order_relaxed)) return true;
    if (node_limit_ && nodes_ >= node_limit_) {
        stop_.store(true, std::memory_order_relaxed);
        return true;
    }
    // The clock is only read every 1024 nodes; once it expires the flag latches.
    if (time_limit_ms_ > 0 && (nodes_ & 1023) == 0
        && (now_ms() - start_ms_) >= time_limit_ms_) {
        stop_.store(true, std::memory_order_relaxed);
        return true;
    }
    return false;
}

// Draw value from the side-to-move's view at 'ply'.  Even plies are the root
// side, which is charged the contempt (so it avoids draws when contempt > 0).
int Searcher::draw_score(int ply) const {
    const int c = g_search_params.contempt;
    return (ply & 1) ? c : -c;
}

bool Searcher::root_excluded(Move m) const {
    for (int i = 0; i < root_excl_n_; ++i) if (root_excl_[i] == m) return true;
    return false;
}

int Searcher::score_to_tt(int score, int ply) {
    if (score >= Eval::MATE - 500)  return score + ply;
    if (score <= -(Eval::MATE - 500)) return score - ply;
    return score;
}

int Searcher::score_from_tt(int score, int ply) {
    if (score >= Eval::MATE - 500)  return score - ply;
    if (score <= -(Eval::MATE - 500)) return score + ply;
    return score;
}

//  Static Exchange Evaluation

int see(const Position& pos, Move m) {
    Square from = m.from();
    Square to   = m.to();

    // Empty target square (quiet move) gains nothing; type_of(NO_PIECE) would be PAWN.
    int gain[32];
    int d = 0;
    gain[d] = m.is_en_passant() ? PIECE_VALUE[PAWN]
            : (pos.piece_on(to) == NO_PIECE ? 0 : PIECE_VALUE[type_of(pos.piece_on(to))]);

    Bitboard occ  = pos.pieces();
    occ ^= sq_bb(from);

    PieceType at  = type_of(pos.piece_on(from));
    Color side    = flip(pos.side_to_move());

    Bitboard from_bb;

    do {
        ++d;
        gain[d] = PIECE_VALUE[at] - gain[d - 1];
        if (std::max(-gain[d - 1], gain[d]) < 0) break;

        from_bb = 0;

        Bitboard p;
        p = Attacks::pawn_attacks[flip(side)][to] & pos.pieces(side, PAWN) & occ;
        if (p) { at = PAWN;   from_bb = p & (0 - p); goto found; }
        p = Attacks::knight_attacks[to] & pos.pieces(side, KNIGHT) & occ;
        if (p) { at = KNIGHT; from_bb = p & (0 - p); goto found; }
        p = Attacks::bishop_attacks(to, occ) & pos.pieces(side, BISHOP) & occ;
        if (p) { at = BISHOP; from_bb = p & (0 - p); goto found; }
        p = Attacks::rook_attacks(to, occ) & pos.pieces(side, ROOK) & occ;
        if (p) { at = ROOK;   from_bb = p & (0 - p); goto found; }
        p = Attacks::queen_attacks(to, occ) & pos.pieces(side, QUEEN) & occ;
        if (p) { at = QUEEN;  from_bb = p & (0 - p); goto found; }
        p = Attacks::king_attacks[to] & pos.pieces(side, KING) & occ;
        if (p) { at = KING;   from_bb = p & (0 - p); goto found; }
        break;

        found:
        occ ^= from_bb;
        side = flip(side);
    } while (from_bb);

    while (--d)
        gain[d - 1] = -std::max(-gain[d - 1], gain[d]);

    return gain[0];
}

//  LMR table

int  Searcher::reductions_[64][64];
bool Searcher::lmr_table_initialized_ = false;

void Searcher::init_lmr_table() {
    if (lmr_table_initialized_) return;
    rebuild_lmr_table();
}

void Searcher::rebuild_lmr_table() {
    const double base = g_search_params.lmr_base    / 100.0;
    const double div  = g_search_params.lmr_divisor / 100.0;
    for (int d = 1; d < 64; ++d)
        for (int i = 1; i < 64; ++i)
            reductions_[d][i] = static_cast<int>(
                base + std::log(static_cast<double>(d))
                     * std::log(static_cast<double>(i)) / div);
    lmr_table_initialized_ = true;
}

//  Repetition

int Searcher::repetition_count(const Position& pos) {
    // Only positions with the same side to move can repeat: 2, 4, 6... plies back,
    // and never further back than the last irreversible move (halfmove clock).
    uint64_t h   = pos.hash();
    int      cnt = 1;
    int      half = pos.halfmove_clock();
    const StateInfo* si = pos.state_ptr();
    if (!si || !si->prev || !si->prev->prev) return 1;
    si = si->prev->prev;
    for (int i = 2; i <= half && si; i += 2) {
        if (si->hash == h) ++cnt;
        if (!si->prev || !si->prev->prev) break;
        si = si->prev->prev;
    }
    return cnt;
}

//  Move ordering

static constexpr int TT_MOVE_SCORE    = 2'000'000;
static constexpr int PROMO_SCORE      = 1'800'000;
static constexpr int GOOD_CAPTURE_BASE= 1'000'000;
static constexpr int KILLER_1_SCORE   =   700'000;
static constexpr int KILLER_2_SCORE   =   600'000;
static constexpr int COUNTER_SCORE    =   500'000;
static constexpr int BAD_CAPTURE_BASE = -500'000;

int Searcher::score_move(const Position& pos, Move m, Move tt_move,
                          Move counter, int ply) const {
    if (m == tt_move) return TT_MOVE_SCORE;

    if (m.is_promotion())
        return PROMO_SCORE + PIECE_VALUE[m.promotion_piece()];

    if (m.is_capture() || m.is_en_passant()) {
        PieceType victim = m.is_en_passant() ? PAWN : type_of(pos.piece_on(m.to()));
        PieceType mover  = type_of(pos.piece_on(m.from()));
        int mvv_lva = PIECE_VALUE[victim] * 10 - PIECE_VALUE[mover];
        return (see(pos, m) >= 0 ? GOOD_CAPTURE_BASE : BAD_CAPTURE_BASE) + mvv_lva;
    }

    if (m == killers_[ply][0]) return KILLER_1_SCORE;
    if (m == killers_[ply][1]) return KILLER_2_SCORE;
    if (m == counter)          return COUNTER_SCORE;

    return history_[pos.side_to_move()][m.from()][m.to()];
}

void Searcher::score_moves(const Position& pos, const MoveList& list, int* scores,
                            Move tt_move, Move counter, int ply) const {
    for (int i = 0; i < list.size; ++i)
        scores[i] = score_move(pos, list.moves[i], tt_move, counter, ply);
}

// Bring the best remaining move to position i.  Picking lazily avoids sorting
// moves that a beta cutoff means we never look at.
Move Searcher::pick_move(MoveList& list, int* scores, int i) {
    int best = i;
    for (int j = i + 1; j < list.size; ++j)
        if (scores[j] > scores[best]) best = j;
    if (best != i) {
        std::swap(list.moves[i], list.moves[best]);
        std::swap(scores[i],     scores[best]);
    }
    return list.moves[i];
}

//  History gravity

static void update_history(int (&hist)[2][64][64], int col,
                            Move m, int bonus) {
    int& h = hist[col][m.from()][m.to()];
    h += bonus - h * std::abs(bonus) / 16384;
}

//  Quiescence search

int Searcher::quiescence(Position& pos, int alpha, int beta,
                          int ply, StateInfo* si_stack) {
    if (should_stop()) return 0;
    if (ply >= MAX_PLY) return Eval::evaluate_fast(pos);

    ++nodes_;

    const bool in_check = pos.in_check();

    if (in_check) {
        // In check: generate all evasions, can't use stand-pat
        MoveList list;
        generate_legal(pos, list);
        if (list.size == 0) return -(Eval::MATE - ply);

        TTEntry tte;
        Move tt_move = NULL_MOVE;
        if (tt_.probe(pos.hash(), tte)) tt_move = tte.move;
        int scores[MoveList::MAX_MOVES];
        score_moves(pos, list, scores, tt_move, NULL_MOVE, ply);

        int best = -Eval::INF;
        for (int i = 0; i < list.size; ++i) {
            const Move m = pick_move(list, scores, i);
            pos.make_move(m, si_stack[ply]);
            int score = -quiescence(pos, -beta, -alpha, ply + 1, si_stack);
            pos.undo_move(m);
            if (should_stop()) return 0;
            best = std::max(best, score);
            alpha = std::max(alpha, score);
            if (alpha >= beta) break;
        }
        return best;
    }

    int stand_pat = Eval::evaluate_fast(pos);
    if (stand_pat >= beta) return beta;

    // Delta pruning: even capturing the best possible piece can't raise alpha
    if (stand_pat + 975 < alpha) return alpha;

    alpha = std::max(alpha, stand_pat);

    MoveList list;
    generate_captures(pos, list);
    int scores[MoveList::MAX_MOVES];
    score_moves(pos, list, scores, NULL_MOVE, NULL_MOVE, ply);

    for (int i = 0; i < list.size; ++i) {
        const Move m = pick_move(list, scores, i);

        // SEE pruning: skip losing captures
        if (!m.is_promotion() && see(pos, m) < 0) continue;

        // Per-move delta
        if (!m.is_promotion()) {
            PieceType victim = m.is_en_passant()
                               ? PAWN : type_of(pos.piece_on(m.to()));
            if (stand_pat + PIECE_VALUE[victim] + g_search_params.delta_margin <= alpha) continue;
        }

        pos.make_move(m, si_stack[ply]);
        int score = -quiescence(pos, -beta, -alpha, ply + 1, si_stack);
        pos.undo_move(m);

        if (should_stop()) return 0;
        if (score >= beta)  return beta;
        if (score > alpha)  alpha = score;
    }

    return alpha;
}

//  Alpha-beta (negamax)

int Searcher::alphabeta(Position& pos, int depth, int alpha, int beta,
                         int ply, StateInfo* si_stack, bool cut_node) {
    if (should_stop()) return 0;

    // Consume the excluded move (set by the singular-extension caller) so it
    // applies to this node only and never leaks into child nodes.
    const Move excluded = excluded_move_;
    excluded_move_ = Move();

    // Mate distance pruning
    alpha = std::max(alpha, -(Eval::MATE - ply));
    beta  = std::min(beta,   (Eval::MATE - ply));
    if (alpha >= beta) return alpha;

    if (depth <= 0)
        return quiescence(pos, alpha, beta, ply, si_stack);

    ++nodes_;

    // Extensions can push a line past the planned depth; the stacks are fixed.
    if (ply >= MAX_PLY - 1) return Eval::evaluate_fast(pos);

    // Fifty-move rule, unless the last move gave mate.
    if (pos.halfmove_clock() >= 100) {
        if (pos.in_check()) {
            MoveList evasions;
            if (generate_legal(pos, evasions) == 0) return -(Eval::MATE - ply);
        }
        return draw_score(ply);
    }
    if (ply > 0 && repetition_count(pos) >= 2) return draw_score(ply);

    const bool is_root = (ply == 0);
    const bool is_pv   = (beta - alpha > 1);

    // Probe transposition table
    uint64_t key = pos.hash();
    TTEntry tte;
    bool tt_hit   = tt_.probe(key, tte);
    Move tt_move  = tt_hit ? tte.move : NULL_MOVE;
    int  tt_score = tt_hit ? score_from_tt(tte.score, ply) : Eval::INF;

    if (!is_root && !excluded.is_valid() && tt_hit && tte.depth >= depth) {
        if (tte.flag == TT_EXACT) return tt_score;
        if (tte.flag == TT_ALPHA && tt_score <= alpha) return alpha;
        if (tte.flag == TT_BETA  && tt_score >= beta)  return beta;
    }

    // Tablebases: an exact result for positions with few enough pieces.
    if (!is_root && !excluded.is_valid()) {
        int wdl = 0;
        if (Syzygy::probe_wdl(pos, wdl)) {
            const int score = wdl > 0 ?  Syzygy::WIN_SCORE - ply
                            : wdl < 0 ? -Syzygy::WIN_SCORE + ply
                            : draw_score(ply);
            tt_.store(key, score, score, NULL_MOVE, std::min(depth + 6, MAX_PLY), TT_EXACT);
            return score;
        }
    }

    const bool in_check = pos.in_check();

    // Check extension
    if (in_check) ++depth;

    if (depth <= 0)
        return quiescence(pos, alpha, beta, ply, si_stack);

    int static_eval = tt_hit ? tte.eval : Eval::evaluate_fast(pos);

    const bool has_pieces = (pos.pieces(pos.side_to_move(), KNIGHT)
                            | pos.pieces(pos.side_to_move(), BISHOP)
                            | pos.pieces(pos.side_to_move(), ROOK)
                            | pos.pieces(pos.side_to_move(), QUEEN)) != 0;

    if (!is_pv && !in_check && !excluded.is_valid()) {
        // Razoring: at depth 1, if static eval is way below alpha, drop to qsearch
        if (g_search_params.use_razoring && depth == 1 && static_eval + g_search_params.razor_margin < alpha)
            return quiescence(pos, alpha, beta, ply, si_stack);

        // Extended futility pruning (reverse futility)
        static constexpr int futility_margins[8] = { 0, 100, 200, 350, 550, 800, 1100, 1450 };
        if (g_search_params.use_reverse_futility && depth <= 7
            && static_eval - futility_margins[depth] * g_search_params.futility_margin_per_ply / 100 >= beta && has_pieces)
            return static_eval;

        // Adaptive null move pruning
        if (g_search_params.use_null_move && depth >= g_search_params.null_move_min_depth
            && static_eval >= beta && has_pieces) {
            int R = g_search_params.null_move_base_R + (depth >= 6 ? 1 : 0)
                      + std::min(3, (static_eval - beta) / 200);
            move_stack_[ply] = NULL_MOVE;   // no countermove after a null move
            pos.make_null_move(si_stack[ply]);
            int null_score = -alphabeta(pos, depth - 1 - R, -beta, -beta + 1,
                                        ply + 1, si_stack, !cut_node);
            pos.undo_null_move();
            if (should_stop()) return 0;

            if (null_score >= beta) {
                // Verification search at high depth to avoid zugzwang mistakes
                if (depth >= 12) {
                    int v = alphabeta(pos, depth - 1 - R, beta - 1, beta,
                                      ply, si_stack, false);
                    if (v < beta) null_score = v;
                }
                if (null_score >= beta) return beta;
            }
        }
    }

    // IID: if PV node with no TT move, do a shallow search first
    if (g_search_params.use_iid && is_pv && !tt_hit && depth >= 6 && !excluded.is_valid()) {
        alphabeta(pos, depth - 4, alpha, beta, ply, si_stack, false);
        if (tt_.probe(key, tte)) tt_move = tte.move;
    }

    // Look up the countermove for the previous move.
    // move_stack_[ply-1] holds the move played one ply above us.
    Move counter = NULL_MOVE;
    if (ply > 0) {
        Move prev = move_stack_[ply - 1];
        if (prev.is_valid()) {
            Piece p = pos.piece_on(prev.to());
            if (p != NO_PIECE)
                counter = countermove_[p][prev.to()];
        }
    }

    // Singular extensions: if TT move is significantly better than all alternatives, extend it
    int extension = 0;
    if (g_search_params.use_singular && !is_root && !excluded.is_valid()
        && tt_hit && tt_move.is_valid() && depth >= 8
        && tte.depth >= depth - 3
        && (tte.flag == TT_EXACT || tte.flag == TT_BETA)
        && std::abs(tt_score) < Eval::MATE - MAX_PLY) {
        int r_beta = tt_score - g_search_params.singular_margin * depth;
        int r_depth = (depth - 1) / 2;

        // Search all other moves at reduced depth; excluded_move_ is consumed
        // by the callee, and the callee neither probes cutoffs from nor stores
        // into the TT for this key.
        excluded_move_ = tt_move;
        int se_score = alphabeta(pos, r_depth, r_beta - 1, r_beta, ply, si_stack, cut_node);
        excluded_move_ = Move();
        if (should_stop()) return 0;

        // If no alternative comes close, the TT move is singular
        if (se_score < r_beta)
            extension = 1;
    }

    MoveList list;
    generate_legal(pos, list);

    if (list.size == 0)
        return in_check ? -(Eval::MATE - ply) : draw_score(ply);

    // ProbCut: if a good capture still beats beta + margin after a reduced
    // search, this node will almost surely fail high.  Non-PV only; captures
    // with non-negative SEE only.
    if (g_search_params.use_probcut && !is_pv && !is_root && !excluded.is_valid()
        && depth >= 5 && !in_check && std::abs(beta) < Eval::MATE - MAX_PLY) {
        const int pb_beta = beta + g_search_params.probcut_margin;
        MoveList caps;
        generate_captures(pos, caps);
        int cap_scores[MoveList::MAX_MOVES];
        score_moves(pos, caps, cap_scores, tt_move, NULL_MOVE, ply);
        for (int i = 0; i < caps.size; ++i) {
            const Move m = pick_move(caps, cap_scores, i);
            if (see(pos, m) < pb_beta - static_eval) continue;
            move_stack_[ply] = m;
            pos.make_move(m, si_stack[ply]);
            int s = -quiescence(pos, -pb_beta, -pb_beta + 1, ply + 1, si_stack);
            if (s >= pb_beta)
                s = -alphabeta(pos, depth - 4, -pb_beta, -pb_beta + 1, ply + 1, si_stack, !cut_node);
            pos.undo_move(m);
            if (should_stop()) return 0;
            if (s >= pb_beta) return s;
        }
    }

    int scores[MoveList::MAX_MOVES];
    score_moves(pos, list, scores, tt_move, counter, ply);

    Move  best_move  = NULL_MOVE;
    int   best_score = -Eval::INF;
    TTFlag tt_flag   = TT_ALPHA;
    int   moves_done = 0;

    // Quiet moves searched before any cutoff (for history malus)
    Move quiets_tried[64];
    int  quiets_count = 0;

    for (int i = 0; i < list.size; ++i) {
        const Move m = pick_move(list, scores, i);

        // Skip excluded move during singular extension verification
        if (excluded.is_valid() && m == excluded)
            continue;
        if (is_root && root_excl_n_ && root_excluded(m))
            continue;

        const bool is_quiet = !m.is_capture() && !m.is_promotion() && !m.is_en_passant();

        // Late move count pruning
        if (g_search_params.use_lmp && !is_root && !in_check && is_quiet && depth <= 3
            && moves_done >= g_search_params.lmp_base + depth * depth)
            continue;

        // SEE pruning for quiet moves at low depth
        if (g_search_params.use_see_pruning && !is_root && !in_check && is_quiet && depth <= 5
            && see(pos, m) < g_search_params.see_quiet_margin * depth)
            continue;

        move_stack_[ply] = m;
        pos.make_move(m, si_stack[ply]);
        ++moves_done;

        if (is_quiet && quiets_count < 64)
            quiets_tried[quiets_count++] = m;

        // Apply singular extension to TT move
        int new_depth = depth - 1 + (extension && m == tt_move ? 1 : 0);
        int score;

        if (i == 0) {
            score = -alphabeta(pos, new_depth, -beta, -alpha, ply + 1, si_stack, false);
        } else {
            // LMR
            int r = 0;
            if (g_search_params.use_lmr && !in_check && is_quiet && moves_done >= 3 && depth >= 3) {
                r = reductions_[std::min(depth, 63)][std::min(moves_done, 63)];
                r += !is_pv;
                r -= (m == tt_move);
                r = std::max(0, std::min(r, new_depth - 1));
            }

            score = -alphabeta(pos, new_depth - r, -alpha - 1, -alpha,
                               ply + 1, si_stack, true);

            if (score > alpha && r > 0)
                score = -alphabeta(pos, new_depth, -alpha - 1, -alpha,
                                   ply + 1, si_stack, !cut_node);

            if (score > alpha && score < beta)
                score = -alphabeta(pos, new_depth, -beta, -alpha,
                                   ply + 1, si_stack, false);
        }

        pos.undo_move(m);

        if (should_stop()) return 0;

        if (score > best_score) {
            best_score = score;
            best_move  = m;
        }

        if (score >= beta) {
            if (is_quiet) {
                // Update killers
                if (killers_[ply][0] != m) {
                    killers_[ply][1] = killers_[ply][0];
                    killers_[ply][0] = m;
                }
                // Countermove: record this move as the answer to the previous one
                if (ply > 0) {
                    Move prev = move_stack_[ply - 1];
                    if (prev.is_valid()) {
                        Piece p = pos.piece_on(prev.to());
                        if (p != NO_PIECE)
                            countermove_[p][prev.to()] = m;
                    }
                }
                // History gravity — bonus for cutoff move
                int bonus = std::min(depth * depth, 400);
                update_history(history_, pos.side_to_move(), m, bonus);
                // Malus for quiets that failed to cut
                for (int q = 0; q < quiets_count - 1; ++q)
                    update_history(history_, pos.side_to_move(), quiets_tried[q], -bonus);
            }
            if (is_root) root_best_ = m;
            if (!excluded.is_valid() && !(is_root && root_excl_n_))
                tt_.store(key, score_to_tt(score, ply), static_eval, m, depth, TT_BETA);
            return score;
        }

        if (score > alpha) {
            alpha   = score;
            tt_flag = TT_EXACT;
        }
    }

    if (is_root) root_best_ = best_move;
    if (!excluded.is_valid() && !(is_root && root_excl_n_))
        tt_.store(key, score_to_tt(best_score, ply), static_eval, best_move, depth, tt_flag);
    return best_score;
}

//  Principal variation (followed through the TT)

// 'first' (if valid) is played first, then the TT move chain is followed.
std::vector<Move> Searcher::pv_moves(Position& pos, Move first, int max_len) {
    std::vector<Move> out;
    StateInfo st[40];
    Move played[40];
    int n = 0;
    Move next = first;
    while (n < max_len && n < 40) {
        if (!next.is_valid()) {
            TTEntry e;
            if (!tt_.probe(pos.hash(), e) || !e.move.is_valid()) break;
            next = e.move;
        }
        MoveList l;
        generate_legal(pos, l);
        bool legal = false;
        for (int i = 0; i < l.size; ++i) if (l.moves[i] == next) { legal = true; break; }
        if (!legal) break;
        out.push_back(next);
        pos.make_move(next, st[n]);
        played[n++] = next;
        next = NULL_MOVE;
        if (pos.halfmove_clock() >= 100 || repetition_count(pos) >= 3) break;
    }
    while (n > 0) pos.undo_move(played[--n]);
    return out;
}

std::string Searcher::pv_string(Position& pos, Move first, int max_len) {
    std::string out;
    for (Move m : pv_moves(pos, first, max_len))
        out += (out.empty() ? "" : " ") + move_to_uci(m);
    return out;
}

//  "Why this move": how the position changes between the root and the end of the PV

std::string Searcher::explain_move(Position& pos, Move best) {
    std::vector<Move> pv = pv_moves(pos, best, 12);
    if (pv.empty()) return "";

    const Color root_side = pos.side_to_move();
    const EvalBreakdown a = Eval::evaluate(pos);

    StateInfo st[40];
    int n = 0;
    for (Move m : pv) pos.make_move(m, st[n++]);
    const EvalBreakdown b = Eval::evaluate(pos);
    const int sign = (pos.side_to_move() == root_side) ? 1 : -1;
    while (n > 0) pos.undo_move(pv[--n]);

    struct Term { const char* name; int delta; };
    std::vector<Term> t = {
        {"material",       sign * b.material    - a.material},
        {"pawn structure", sign * b.pawn_struct - a.pawn_struct},
        {"mobility",       sign * b.mobility    - a.mobility},
        {"king safety",    sign * b.king_safety - a.king_safety},
        {"bishop pair",    sign * b.bishop_pair - a.bishop_pair},
        {"rook files",     sign * b.rook_files  - a.rook_files},
        {"outposts",       sign * b.outposts    - a.outposts},
    };
    std::sort(t.begin(), t.end(), [](const Term& x, const Term& y) {
        return std::abs(x.delta) > std::abs(y.delta); });

    std::ostringstream o;
    o << std::fixed << std::setprecision(2);
    o << "info string why " << move_to_uci(best) << " (after " << pv.size() << " plies):";
    int shown = 0;
    for (const Term& x : t) {
        if (std::abs(x.delta) < 5 || shown == 3) continue;
        o << (shown ? ", " : " ") << (x.delta >= 0 ? "+" : "") << x.delta / 100.0 << " " << x.name;
        ++shown;
    }
    if (!shown) o << " no clear positional change";
    const int d = sign * b.network - a.network;
    o << "  [network " << (d >= 0 ? "+" : "") << d / 100.0 << "]";
    o << "\n";
    return o.str();
}

//  Human-like move choice

Move Searcher::choose_with_temperature(const std::vector<PVLine>& lines, int temperature) {
    if (lines.empty()) return NULL_MOVE;
    const int best = lines[0].score;
    // Never throw away a found mate or choose a clearly losing line.
    if (Eval::is_mate(best) || temperature <= 0) return lines[0].move;

    static thread_local std::mt19937 rng{std::random_device{}()};
    std::vector<double> w;
    for (const PVLine& l : lines) {
        const bool ok = l.move.is_valid() && l.score >= best - 150 && !Eval::is_mate(l.score);
        w.push_back(ok ? std::exp((l.score - best) / static_cast<double>(temperature)) : 0.0);
    }
    std::discrete_distribution<int> dist(w.begin(), w.end());
    return lines[dist(rng)].move;
}

//  Iterative deepening

Searcher::Searcher(TranspositionTable& tt) : tt_(tt) {
    init_lmr_table();
    // Allocate search stack on heap for thread safety
    si_stack_ = std::make_unique<StateInfo[]>(MAX_PLY + 4);
}

SearchResult Searcher::search(Position& pos, const SearchLimits& limits) {
    stop_.store(false, std::memory_order_relaxed);
    nodes_ = 0;
    node_limit_ = limits.nodes;
    root_excl_n_ = 0;
    root_best_ = NULL_MOVE;
    std::memset(killers_,         0, sizeof(killers_));
    std::memset(history_,         0, sizeof(history_));
    std::memset(countermove_,     0, sizeof(countermove_));

    if (!helper_) tt_.new_search();

    start_ms_      = now_ms();
    time_limit_ms_ = 0;

    const int overhead = std::max(0, limits.move_overhead);
    if (limits.movetime > 0) {
        time_limit_ms_ = std::max(1, limits.movetime - overhead);
    } else if (limits.wtime > 0 || limits.btime > 0) {
        int our_time  = (pos.side_to_move() == WHITE) ? limits.wtime : limits.btime;
        int our_inc   = (pos.side_to_move() == WHITE) ? limits.winc  : limits.binc;
        int movestogo = limits.movestogo > 0 ? limits.movestogo : 30;
        time_limit_ms_ = (our_time / movestogo) + our_inc / 2;
        time_limit_ms_ = std::min(time_limit_ms_, (int64_t)(our_time * 70 / 100));
        time_limit_ms_ = std::max<int64_t>(1, std::min<int64_t>(time_limit_ms_, our_time - overhead));
    }

    StateInfo* si_stack = si_stack_.get();

    SearchResult result;
    result.best_move = NULL_MOVE;
    result.score     = 0;
    result.depth     = 0;

    MoveList root_moves;
    generate_legal(pos, root_moves);
    if (root_moves.size == 0) return result;
    result.best_move = root_moves.moves[0];

    const int n_lines = std::max(1, std::min({limits.multipv, root_moves.size, 8}));
    std::vector<PVLine> lines, last_lines;

    int max_depth = limits.infinite ? MAX_PLY : std::min(limits.depth, MAX_PLY);
    int prev_score = 0;

    for (int depth = 1; depth <= max_depth; ++depth) {
        first_iteration_ = (depth == 1);
        lines.clear();
        bool complete = true;

        for (int li = 0; li < n_lines && complete; ++li) {
            root_excl_n_ = li;
            for (int k = 0; k < li; ++k) root_excl_[k] = lines[k].move;
            root_best_ = NULL_MOVE;

            int score;
            if (li == 0 && depth >= 4) {
                int delta = g_search_params.aspiration_window_init;
                int a_lo  = prev_score - delta;
                int a_hi  = prev_score + delta;
                while (true) {
                    score = alphabeta(pos, depth, a_lo, a_hi, 0, si_stack, false);
                    if (should_stop()) { complete = false; break; }

                    if      (score <= a_lo) { a_hi = (a_lo + a_hi) / 2; a_lo -= delta; delta *= 2; }
                    else if (score >= a_hi) { a_hi += delta; delta *= 2; }
                    else break;

                    if (a_lo <= -Eval::INF / 2 && a_hi >= Eval::INF / 2) {
                        score = alphabeta(pos, depth, -Eval::INF, Eval::INF, 0, si_stack, false);
                        break;
                    }
                }
            } else {
                score = alphabeta(pos, depth, -Eval::INF, Eval::INF, 0, si_stack, false);
            }

            if (should_stop()) complete = false;
            if (!complete) break;
            if (!root_best_.is_valid()) { complete = false; break; }
            lines.push_back({root_best_, score, ""});
        }
        root_excl_n_ = 0;

        if (!complete || lines.empty()) break;   // keep the previous iteration's result

        prev_score = lines[0].score;

        // Age history after each completed depth
        for (int c = 0; c < 2; ++c)
            for (int f = 0; f < 64; ++f)
                for (int t = 0; t < 64; ++t)
                    history_[c][f][t] /= 2;

        result.best_move = lines[0].move;
        result.score     = lines[0].score;
        result.depth     = depth;
        last_lines       = lines;

        if (silent_) continue;

        int64_t  elapsed = now_ms() - start_ms_;
        uint64_t nps     = elapsed > 0
                           ? (nodes_ * 1000ULL / static_cast<uint64_t>(elapsed))
                           : nodes_;

        for (size_t li = 0; li < lines.size(); ++li) {
            const int score = lines[li].score;
            std::cout << "info depth " << depth;
            if (n_lines > 1) std::cout << " multipv " << (li + 1);
            std::cout << " score ";
            if (Eval::is_mate(score)) {
                int mate_in = (score > 0)
                    ? (Eval::MATE - score + 1) / 2
                    : -(Eval::MATE + score + 1) / 2;
                std::cout << "mate " << mate_in;
            } else {
                std::cout << "cp " << score;
            }
            std::cout << " nodes "   << nodes_
                      << " nps "     << nps
                      << " hashfull "<< tt_.hashfull()
                      << " time "    << elapsed
                      << " pv "      << pv_string(pos, lines[li].move, 10)
                      << "\n";
        }
        std::cout.flush();
    }

    // Human-like play: sample among the near-best lines instead of always
    // taking the top one.  The personality shifts the temperature.
    if (limits.temperature > 0 && last_lines.size() > 1) {
        const int T = std::max(1, limits.temperature + g_search_params.temperature_bias);
        Move m = choose_with_temperature(last_lines, T);
        if (m.is_valid()) {
            result.best_move = m;
            for (const PVLine& l : last_lines) if (l.move == m) result.score = l.score;
        }
    }

    if (limits.explain && !silent_) {
        std::cout << explain_move(pos, result.best_move);
        std::cout.flush();
    }
    return result;
}
