// tools/datagen.cpp
//
// Self-play training-data generator.  Plays games with the engine itself at a
// fixed node budget per move and writes HalfKP feature records straight into
// the "MFTS" format that training/core/dataset.py reads (no FEN round trip):
//
//   Header (16 bytes): "MFTS", uint32 version=1, uint64 record_count
//   Record (136 bytes): uint16 us_features[32], uint16 them_features[32],
//                       float32 score (cp), float32 result (1.0 win / 0.5 draw
//                       / 0.0 loss), both from the side to move's point of view
//   Unused feature slots hold 0xFFFF.
//
// Position selection (so the network sees quiet, informative positions):
//   * games start from a random opening of 8-9 legal plies, rejected if the
//     network evaluation is outside +-80 cp
//   * skipped: positions in check, positions whose best move is a capture or
//     promotion, mate scores, |score| > 2000, duplicates
// Game adjudication: win if |score| >= 2500 for 4 plies; draw if ply >= 80 and
// |score| <= 10 for 8 plies; hard cap 400 plies; 3-fold / 50-move / material.
//
// Usage (run several processes with different --seed):
//   datagen --out DIR/prefix --seed 1 --nodes 5000 --seconds 600
//           [--positions N] [--nnue weights.bin] [--hash 16] [--fen-out file]
//
// Shards of 1M records are rotated: prefix_<seed>_<n>.bin

#include "board/position.h"
#include "movegen/movegen.h"
#include "movegen/magic.h"
#include "core/zobrist.h"
#include "search/search.h"
#include "search/personality.h"
#include "nnue/nnue.h"
#include "nnue/features.h"
#include "eval/eval.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

constexpr int FEATURES_PER_SIDE = 32;
constexpr uint16_t SENTINEL = 0xFFFF;
constexpr long SHARD_RECORDS = 1'000'000;

struct Record {
    uint16_t us[FEATURES_PER_SIDE];      // side to move
    uint16_t them[FEATURES_PER_SIDE];
    float    score;
    float    result;
};
static_assert(sizeof(Record) == 136, "record layout must be 136 bytes");

class ShardWriter {
public:
    ShardWriter(std::string prefix, int seed) : prefix_(std::move(prefix)), seed_(seed) {}
    ~ShardWriter() { close(); }

    void write(const Record& r) {
        if (!f_) open_next();
        std::fwrite(&r, sizeof r, 1, f_);
        if (++count_in_shard_ >= SHARD_RECORDS) close();
        ++total_;
    }
    void close() {
        if (!f_) return;
        std::fseek(f_, 8, SEEK_SET);
        uint64_t n = static_cast<uint64_t>(count_in_shard_);
        std::fwrite(&n, sizeof n, 1, f_);
        std::fclose(f_);
        f_ = nullptr;
        count_in_shard_ = 0;
    }
    long total() const { return total_; }

private:
    void open_next() {
        std::string path = prefix_ + "_" + std::to_string(seed_) + "_" + std::to_string(shard_++) + ".bin";
        f_ = std::fopen(path.c_str(), "wb");
        if (!f_) { std::perror("datagen: cannot open shard"); std::exit(1); }
        const char magic[4] = {'M', 'F', 'T', 'S'};
        uint32_t version = 1;
        uint64_t zero = 0;
        std::fwrite(magic, 1, 4, f_);
        std::fwrite(&version, 4, 1, f_);
        std::fwrite(&zero, 8, 1, f_);
    }
    std::string prefix_;
    int seed_;
    std::FILE* f_ = nullptr;
    long count_in_shard_ = 0, total_ = 0;
    int shard_ = 0;
};

// `result` is filled in when the game ends.
Record make_record(const Position& pos, int stm_score) {
    Record r;
    std::memset(r.us, 0xFF, sizeof r.us);
    std::memset(r.them, 0xFF, sizeof r.them);
    const Color stm = pos.side_to_move();
    int n = 0;
    for_each_halfkp_feature(pos, stm, [&](int idx) { if (n < FEATURES_PER_SIDE) r.us[n++] = static_cast<uint16_t>(idx); });
    n = 0;
    for_each_halfkp_feature(pos, stm == WHITE ? BLACK : WHITE, [&](int idx) { if (n < FEATURES_PER_SIDE) r.them[n++] = static_cast<uint16_t>(idx); });
    r.score  = static_cast<float>(stm_score);
    r.result = 0.5f;
    return r;
}

bool insufficient_material(const Position& p) {
    if (p.pieces(PAWN) | p.pieces(ROOK) | p.pieces(QUEEN)) return false;
    const int minors = popcount(p.pieces(KNIGHT) | p.pieces(BISHOP));
    return minors <= 1;   // K v K, K+minor v K
}

struct Pending { Record r; Color stm; };

} // namespace

int main(int argc, char** argv) {
    std::string out_prefix, nnue_path, fen_out;
    int seed = 1, nodes = 5000, hash_mb = 16;
    double seconds = 0;
    long target = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if      (a == "--out")       out_prefix = next();
        else if (a == "--seed")      seed = std::atoi(next().c_str());
        else if (a == "--nodes")     nodes = std::atoi(next().c_str());
        else if (a == "--seconds")   seconds = std::atof(next().c_str());
        else if (a == "--positions") target = std::atol(next().c_str());
        else if (a == "--hash")      hash_mb = std::atoi(next().c_str());
        else if (a == "--nnue")      nnue_path = next();
        else if (a == "--fen-out")   fen_out = next();
        else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); return 1; }
    }
    if (out_prefix.empty() || (seconds <= 0 && target <= 0)) {
        std::fprintf(stderr, "usage: datagen --out PREFIX [--seed N] [--nodes N] (--seconds S | --positions N) "
                             "[--nnue file] [--hash MB] [--fen-out file]\n");
        return 1;
    }

    Zobrist::init();
    Magics::init();
    Personality::init();
    if (!nnue_path.empty() && !nnue_load(nnue_path)) { std::fprintf(stderr, "NNUE load failed\n"); return 1; }

    std::mt19937_64 rng(0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(seed) + 12345);
    TranspositionTable tt(hash_mb);
    Searcher searcher(tt);
    searcher.set_silent(true);

    ShardWriter writer(out_prefix, seed);
    std::FILE* fen_f = fen_out.empty() ? nullptr : std::fopen(fen_out.c_str(), "w");
    std::unordered_set<uint64_t> seen;

    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    long games = 0, skipped_openings = 0, adj_win = 0, adj_draw = 0, mates = 0, other_draw = 0;
    double next_report = 30;
    std::vector<StateInfo> states(520);

    while ((seconds <= 0 || elapsed() < seconds) && (target <= 0 || writer.total() < target)) {
        // ---- random opening ---------------------------------------------------
        Position pos;
        pos.set_startpos(states[0]);
        int ply = 0;
        const int random_plies = 8 + static_cast<int>(rng() & 1);
        bool ok = true;
        for (int i = 0; i < random_plies; ++i) {
            MoveList l; generate_legal(pos, l);
            if (!l.size) { ok = false; break; }
            pos.make_move(l.moves[rng() % l.size], states[++ply]);
        }
        if (ok) {
            MoveList l; generate_legal(pos, l);
            if (!l.size || std::abs(Eval::evaluate(pos).total) > 80) ok = false;
        }
        if (!ok) { ++skipped_openings; continue; }

        // ---- play the game ----------------------------------------------------
        tt.clear();
        std::vector<Pending> pending;
        std::vector<uint64_t> history;
        std::vector<std::string> fens;
        int win_streak = 0, win_sign = 0, draw_streak = 0;
        float result = 0.5f;
        bool finished = false;

        while (!finished && ply < 500) {
            history.push_back(pos.hash());
            MoveList legal; generate_legal(pos, legal);
            if (!legal.size) {
                if (pos.in_check()) { result = (pos.side_to_move() == WHITE) ? 0.0f : 1.0f; ++mates; }
                else { result = 0.5f; ++other_draw; }
                finished = true; break;
            }
            if (pos.halfmove_clock() >= 100 || insufficient_material(pos)) { result = 0.5f; ++other_draw; finished = true; break; }
            int reps = 0;
            for (uint64_t h : history) reps += (h == pos.hash());
            if (reps >= 3) { result = 0.5f; ++other_draw; finished = true; break; }

            nnue_prepare_root(pos);
            SearchLimits lim;
            lim.nodes = static_cast<uint64_t>(nodes);
            lim.depth = 40;
            SearchResult sr = searcher.search(pos, lim);
            if (!sr.best_move.is_valid()) { result = 0.5f; finished = true; break; }

            const int stm_score   = sr.score;
            const int white_score = (pos.side_to_move() == WHITE) ? stm_score : -stm_score;
            const Move bm = sr.best_move;

            // ---- record this position if it is quiet and informative -----------
            const bool quiet = !pos.in_check() && !bm.is_capture() && !bm.is_promotion()
                            && !bm.is_en_passant();
            if (quiet && !Eval::is_mate(stm_score) && std::abs(stm_score) <= 2000
                && seen.insert(pos.hash()).second) {
                Pending p{make_record(pos, stm_score), pos.side_to_move()};
                pending.push_back(p);
                if (fen_f) fens.push_back(pos.to_fen());
            }

            // ---- adjudication ----------------------------------------------------
            if (std::abs(white_score) >= 2500) {
                const int sgn = white_score > 0 ? 1 : -1;
                win_streak = (sgn == win_sign) ? win_streak + 1 : 1;
                win_sign = sgn;
            } else win_streak = 0;
            if (win_streak >= 4) { result = win_sign > 0 ? 1.0f : 0.0f; ++adj_win; finished = true; break; }

            draw_streak = (ply >= 80 && std::abs(white_score) <= 10) ? draw_streak + 1 : 0;
            if (draw_streak >= 8) { result = 0.5f; ++adj_draw; finished = true; break; }

            pos.make_move(bm, states[++ply]);
        }
        if (!finished) { result = 0.5f; ++other_draw; }

        for (size_t i = 0; i < pending.size(); ++i) {
            pending[i].r.result = (pending[i].stm == WHITE) ? result : 1.0f - result;
            writer.write(pending[i].r);
            if (fen_f) std::fprintf(fen_f, "%s | %.0f | %.1f\n", fens[i].c_str(), pending[i].r.score, pending[i].r.result);
        }
        ++games;

        if (elapsed() >= next_report) {
            next_report += 30;
            const double t = elapsed();
            std::fprintf(stderr, "[seed %d] %.0fs  games %ld  positions %ld  (%.0f pos/s, %.2fM/hour)\n", seed, t, games,
                         writer.total(), writer.total() / t, writer.total() / t * 3600 / 1e6);
        }
    }
    writer.close();
    if (fen_f) std::fclose(fen_f);
    const double t = elapsed();
    std::fprintf(stderr,
        "[seed %d] DONE %.0fs  games %ld  positions %ld  (%.0f pos/s)  mates %ld  adj_win %ld  adj_draw %ld  other_draw %ld  rejected_openings %ld\n",
        seed, t, games, writer.total(), writer.total() / t, mates, adj_win, adj_draw, other_draw, skipped_openings);
    return 0;
}
