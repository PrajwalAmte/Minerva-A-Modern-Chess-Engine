#include "search/search.h"
#include "eval/eval.h"
#include "movegen/movegen.h"
#include "movegen/attacks.h"
#include "core/bitboard.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <cstring>
#include <cmath>

//  TranspositionTable 

TranspositionTable::TranspositionTable(size_t mb)
    : table_(nullptr), slots_(0), gen_(0)
{
    size_t bytes = mb * 1024 * 1024;
    slots_ = 1;
    while ((slots_ * 2) * sizeof(TTSlot) <= bytes)
        slots_ *= 2;
    table_ = new TTSlot[slots_]();
}

TranspositionTable::~TranspositionTable() { delete[] table_; }

void TranspositionTable::clear() {
    std::memset(table_, 0, slots_ * sizeof(TTSlot));
    gen_ = 0;
}

void TranspositionTable::new_search() { ++gen_; }

bool TranspositionTable::probe(uint64_t key, TTEntry& out) const {
    const TTSlot& slot = table_[key & (slots_ - 1)];
    uint32_t k16 = static_cast<uint32_t>(key >> 32);
    for (int i = 0; i < 2; ++i) {
        if (slot.e[i].flag != TT_NONE && slot.e[i].key16 == k16) {
            out = slot.e[i];
            return true;
        }
    }
    return false;
}

void TranspositionTable::store(uint64_t key, int score, int eval,
                                Move best, int depth, TTFlag flag) {
    TTSlot& slot = table_[key & (slots_ - 1)];
    uint32_t k16 = static_cast<uint32_t>(key >> 32);

    // Bucket-0: depth-preferred.  Bucket-1: always-replace.
    int idx = 1;
    TTEntry& b0 = slot.e[0];
    if (b0.flag == TT_NONE || b0.key16 == k16
        || b0.gen != gen_ || depth >= static_cast<int>(b0.depth))
        idx = 0;

    TTEntry& e = slot.e[idx];
    Move stored_move = best.is_valid() ? best
                     : (e.key16 == k16 ? e.move : NULL_MOVE);

    e.key16 = k16;
    e.score = static_cast<int16_t>(score);
    e.eval  = static_cast<int16_t>(eval);
    e.move  = stored_move;
    e.depth = static_cast<uint8_t>(std::min(depth, 255));
    e.gen   = gen_;
    e.flag  = flag;
}

int TranspositionTable::hashfull() const {
    int filled = 0;
    int sample = static_cast<int>(std::min(slots_, size_t(500)));
    for (int i = 0; i < sample; ++i)
        for (int j = 0; j < 2; ++j)
            if (table_[i].e[j].flag != TT_NONE && table_[i].e[j].gen == gen_)
                ++filled;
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
        s += pc[m.promotion_piece()];  // KNIGHT=0, BISHOP=1, ROOK=2, QUEEN=3
    }
    return s;
}

int64_t Searcher::now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(
        steady_clock::now().time_since_epoch()).count();
}

bool Searcher::should_stop() const {
    if (stop_.load(std::memory_order_relaxed)) return true;
    if (time_limit_ms_ > 0 && (now_ms() - start_ms_) >= time_limit_ms_) return true;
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

    PieceType target = m.is_en_passant() ? PAWN : type_of(pos.piece_on(to));
    int gain[32];
    int d = 0;
    gain[d] = PIECE_VALUE[target];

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
        if (p) { at = PAWN;   from_bb = p & -static_cast<int64_t>(p); goto found; }
        p = Attacks::knight_attacks[to] & pos.pieces(side, KNIGHT) & occ;
        if (p) { at = KNIGHT; from_bb = p & -static_cast<int64_t>(p); goto found; }
        p = Attacks::bishop_attacks(to, occ) & pos.pieces(side, BISHOP) & occ;
        if (p) { at = BISHOP; from_bb = p & -static_cast<int64_t>(p); goto found; }
        p = Attacks::rook_attacks(to, occ) & pos.pieces(side, ROOK) & occ;
        if (p) { at = ROOK;   from_bb = p & -static_cast<int64_t>(p); goto found; }
        p = Attacks::queen_attacks(to, occ) & pos.pieces(side, QUEEN) & occ;
        if (p) { at = QUEEN;  from_bb = p & -static_cast<int64_t>(p); goto found; }
        p = Attacks::king_attacks[to] & pos.pieces(side, KING) & occ;
        if (p) { at = KING;   from_bb = p & -static_cast<int64_t>(p); goto found; }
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
    for (int d = 1; d < 64; ++d)
        for (int i = 1; i < 64; ++i)
            reductions_[d][i] = static_cast<int>(
                0.75 + std::log(static_cast<double>(d))
                     * std::log(static_cast<double>(i)) / 2.25);
    lmr_table_initialized_ = true;
}

//  Repetition 

int Searcher::repetition_count(const Position& pos) {
    uint64_t h   = pos.hash();
    int      cnt = 1;
    int      half = pos.halfmove_clock();
    const StateInfo* si = pos.si_ptr();
    if (!si || !si->prev) return 1;
    si = si->prev;
    for (int i = 0; i < half - 1 && si; i += 2) {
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

void Searcher::sort_moves(const Position& pos, MoveList& list,
                           Move tt_move, Move counter, int ply) const {
    int scores[MoveList::MAX_MOVES];
    for (int i = 0; i < list.size; ++i)
        scores[i] = score_move(pos, list.moves[i], tt_move, counter, ply);

    for (int i = 0; i < list.size; ++i) {
        int best = i;
        for (int j = i + 1; j < list.size; ++j)
            if (scores[j] > scores[best]) best = j;
        if (best != i) {
            std::swap(list.moves[i], list.moves[best]);
            std::swap(scores[i],     scores[best]);
        }
    }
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
    if (ply >= MAX_PLY) return Eval::evaluate(pos).total;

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
        sort_moves(pos, list, tt_move, NULL_MOVE, ply);

        int best = -Eval::INF;
        for (int i = 0; i < list.size; ++i) {
            pos.make_move(list.moves[i], si_stack[ply]);
            int score = -quiescence(pos, -beta, -alpha, ply + 1, si_stack);
            pos.undo_move(list.moves[i]);
            if (should_stop()) return 0;
            best = std::max(best, score);
            alpha = std::max(alpha, score);
            if (alpha >= beta) break;
        }
        return best;
    }

    int stand_pat = Eval::evaluate(pos).total;
    if (stand_pat >= beta) return beta;

    // Delta pruning: even capturing the best possible piece can't raise alpha
    if (stand_pat + 975 < alpha) return alpha;

    alpha = std::max(alpha, stand_pat);

    MoveList list;
    generate_captures(pos, list);
    sort_moves(pos, list, NULL_MOVE, NULL_MOVE, ply);

    for (int i = 0; i < list.size; ++i) {
        Move m = list.moves[i];

        // SEE pruning: skip losing captures
        if (!m.is_promotion() && see(pos, m) < 0) continue;

        // Per-move delta
        if (!m.is_promotion()) {
            PieceType victim = m.is_en_passant()
                               ? PAWN : type_of(pos.piece_on(m.to()));
            if (stand_pat + PIECE_VALUE[victim] + 200 <= alpha) continue;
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

    // Mate distance pruning
    alpha = std::max(alpha, -(Eval::MATE - ply));
    beta  = std::min(beta,   (Eval::MATE - ply));
    if (alpha >= beta) return alpha;

    if (depth <= 0)
        return quiescence(pos, alpha, beta, ply, si_stack);

    ++nodes_;

    if (pos.halfmove_clock() >= 100) return Eval::DRAW;
    if (ply > 0 && repetition_count(pos) >= 2) return Eval::DRAW;

    const bool is_root = (ply == 0);
    const bool is_pv   = (beta - alpha > 1);

    // Probe transposition table
    uint64_t key = pos.hash();
    TTEntry tte;
    bool tt_hit   = tt_.probe(key, tte);
    Move tt_move  = tt_hit ? tte.move : NULL_MOVE;
    int  tt_score = tt_hit ? score_from_tt(tte.score, ply) : Eval::INF;

    if (!is_root && tt_hit && tte.depth >= depth) {
        if (tte.flag == TT_EXACT) return tt_score;
        if (tte.flag == TT_ALPHA && tt_score <= alpha) return alpha;
        if (tte.flag == TT_BETA  && tt_score >= beta)  return beta;
    }

    const bool in_check = pos.in_check();

    // Check extension
    if (in_check) ++depth;

    if (depth <= 0)
        return quiescence(pos, alpha, beta, ply, si_stack);

    int static_eval = tt_hit ? tte.eval : Eval::evaluate(pos).total;

    const bool has_pieces = (pos.pieces(pos.side_to_move(), KNIGHT)
                            | pos.pieces(pos.side_to_move(), BISHOP)
                            | pos.pieces(pos.side_to_move(), ROOK)
                            | pos.pieces(pos.side_to_move(), QUEEN)) != 0;

    if (!is_pv && !in_check) {
        // Razoring: at depth 1, if static eval is way below alpha, drop to qsearch
        if (depth == 1 && static_eval + 300 < alpha)
            return quiescence(pos, alpha, beta, ply, si_stack);

        // Extended futility pruning (reverse futility)
        static constexpr int futility_margins[8] = { 0, 100, 200, 350, 550, 800, 1100, 1450 };
        if (depth <= 7 && static_eval - futility_margins[depth] >= beta && has_pieces)
            return static_eval;

        // Adaptive null move pruning
        if (!in_check && depth >= 3 && static_eval >= beta && has_pieces) {
            int R = 3 + (depth >= 6 ? 1 : 0)
                      + std::min(3, (static_eval - beta) / 200);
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
    if (is_pv && !tt_hit && depth >= 6) {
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
    if (tt_hit && tt_move.is_valid() && depth >= 8 && !in_check && tte.flag == TT_EXACT) {
        int r_beta = tte.score - 2 * depth;
        int r_depth = (depth - 1) / 2;
        
        // Temporarily exclude the TT move and search at reduced depth
        excluded_move_ = tt_move;
        int se_score = alphabeta(pos, r_depth, r_beta - 1, r_beta, ply, si_stack, cut_node);
        excluded_move_ = Move();
        
        // If no alternative comes close, the TT move is singular
        if (se_score < r_beta) {
            extension = 1;
        }
    }

    // ProbCut: at high depth, if shallow search shows score >> beta, prune aggressively
    if (!is_root && depth >= 5 && !in_check && std::abs(beta) < Eval::MATE - MAX_PLY) {
        int pb_beta = beta + 200;
        int pb_depth = depth - 4;
        int pb_score = alphabeta(pos, pb_depth, pb_beta - 1, pb_beta, ply, si_stack, !cut_node);
        
        if (pb_score >= pb_beta) {
            return pb_score;
        }
    }

    MoveList list;
    generate_legal(pos, list);

    if (list.size == 0)
        return in_check ? -(Eval::MATE - ply) : Eval::DRAW;

    sort_moves(pos, list, tt_move, counter, ply);

    Move  best_move  = NULL_MOVE;
    int   best_score = -Eval::INF;
    TTFlag tt_flag   = TT_ALPHA;
    int   moves_done = 0;
    int   cutoff_count = 0;  // Multi-cut pruning tracker

    // Quiet moves searched before any cutoff (for history malus)
    Move quiets_tried[64];
    int  quiets_count = 0;

    for (int i = 0; i < list.size; ++i) {
        Move m = list.moves[i];

        // Skip excluded move during singular extension verification
        if (excluded_move_.is_valid() && m == excluded_move_)
            continue;

        const bool is_quiet = !m.is_capture() && !m.is_promotion() && !m.is_en_passant();

        // Late move count pruning
        if (!is_root && !in_check && is_quiet && depth <= 3
            && moves_done >= 3 + depth * depth)
            continue;

        // SEE pruning for quiet moves at low depth
        if (!is_root && !in_check && is_quiet && depth <= 5 && see(pos, m) < -50 * depth)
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
            if (!in_check && is_quiet && moves_done >= 3 && depth >= 3) {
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
            ++cutoff_count;
            
            // Multi-cut pruning: if 3+ moves cause beta cutoffs, position is too good
            if (!is_root && depth >= 6 && cutoff_count >= 3) {
                return beta;
            }
            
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
            tt_.store(key, score_to_tt(score, ply), static_eval, m, depth, TT_BETA);
            return score;
        }

        if (score > alpha) {
            alpha   = score;
            tt_flag = TT_EXACT;
        }
    }

    tt_.store(key, score_to_tt(best_score, ply), static_eval, best_move, depth, tt_flag);
    return best_score;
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
    tt_hits_ = tt_misses_ = qsearch_nodes_ = 0;
    beta_cutoffs_ = first_move_cutoffs_ = 0;
    std::memset(killers_,         0, sizeof(killers_));
    std::memset(history_,         0, sizeof(history_));
    std::memset(countermove_,     0, sizeof(countermove_));
    std::memset(capture_history_, 0, sizeof(capture_history_));

    tt_.new_search();

    start_ms_      = now_ms();
    time_limit_ms_ = 0;

    if (limits.movetime > 0) {
        time_limit_ms_ = limits.movetime;
    } else if (limits.wtime > 0 || limits.btime > 0) {
        int our_time  = (pos.side_to_move() == WHITE) ? limits.wtime : limits.btime;
        int our_inc   = (pos.side_to_move() == WHITE) ? limits.winc  : limits.binc;
        int movestogo = limits.movestogo > 0 ? limits.movestogo : 30;
        time_limit_ms_ = (our_time / movestogo) + our_inc / 2;
        time_limit_ms_ = std::min(time_limit_ms_, (int64_t)(our_time * 70 / 100));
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

    int max_depth = limits.infinite ? MAX_PLY : std::min(limits.depth, MAX_PLY);
    int prev_score = 0;

    for (int depth = 1; depth <= max_depth; ++depth) {
        int score;

        if (depth >= 4) {
            int delta = 25;
            int a_lo  = prev_score - delta;
            int a_hi  = prev_score + delta;

            while (true) {
                score = alphabeta(pos, depth, a_lo, a_hi, 0, si_stack, false);
                if (should_stop()) goto search_done;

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

        if (should_stop() && depth > 1) break;

        prev_score = score;

        // Age history after each completed depth
        for (int c = 0; c < 2; ++c)
            for (int f = 0; f < 64; ++f)
                for (int t = 0; t < 64; ++t)
                    history_[c][f][t] /= 2;

        // Retrieve best move from TT
        {
            TTEntry tte;
            if (tt_.probe(pos.hash(), tte) && tte.move.is_valid())
                result.best_move = tte.move;
        }

        result.score = score;
        result.depth = depth;

        int64_t  elapsed = now_ms() - start_ms_;
        uint64_t nps     = elapsed > 0
                           ? (nodes_ * 1000ULL / static_cast<uint64_t>(elapsed))
                           : nodes_;

        std::cout << "info depth " << depth << " score ";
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
                  << " pv "      << move_to_uci(result.best_move)
                  << "\n";
        std::cout.flush();

        if (should_stop()) break;
    }

search_done:
    return result;
}
