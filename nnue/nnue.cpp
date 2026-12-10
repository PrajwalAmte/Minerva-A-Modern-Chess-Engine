#include "nnue/nnue.h"
#include "nnue/features.h"
#include "core/bitboard.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define MINERVA_NEON_DOT 1
#endif


// Binary weight file format
//   Offset  Bytes   Field
//   0       4       Magic 0x4D4E5545 ("MNUE")
//   4       8       arch_hash (FNV-1a over architecture constants)
//   12      ...     ft_weights  [NNUE_FT_IN][NNUE_L1]  int16
//   +       ...     ft_biases   [NNUE_L1]               int16
//   +       ...     l2_weights  [2*NNUE_L1][NNUE_L2]   int8
//   +       ...     l2_biases   [NNUE_L2]               int32
//   +       ...     l3_weights  [NNUE_L2]               int16
//   +       4       l3_bias                             int32

static constexpr uint32_t NNUE_MAGIC = 0x4D4E5545u;

// FNV-1a 64-bit hash of architecture constants.
// Changing any constant invalidates existing weight files.
static uint64_t compute_arch_hash() {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= static_cast<uint8_t>(v >> (i * 8));
            h *= 1099511628211ULL;
        }
    };
    mix(static_cast<uint64_t>(NNUE_FT_IN));
    mix(static_cast<uint64_t>(NNUE_L1));
    mix(static_cast<uint64_t>(NNUE_L2));
    mix(static_cast<uint64_t>(NNUE_L2_SHIFT));
    mix(static_cast<uint64_t>(NNUE_FT_SHIFT));
    mix(static_cast<uint64_t>(NNUE_SCALE));
    mix(static_cast<uint64_t>(NNUE_FEATURES));
    return h;
}

struct NNUEWeights {
    int16_t ft_weights[NNUE_FT_IN][NNUE_L1];   // 40960 × 512 × 2 ≈ 40 MB
    int16_t ft_biases[NNUE_L1];
    int8_t  l2_weights[2 * NNUE_L1][NNUE_L2];
    int32_t l2_biases[NNUE_L2];
    int16_t l3_weights[NNUE_L2];
    int32_t l3_bias;

    // Derived at load time (not in the file): L2 weights regrouped so that four
    // consecutive inputs for one output are adjacent: [input/4][output][input%4].
    // This is the layout the NEON sdot kernel consumes.
    alignas(16) int8_t l2_t[(2 * NNUE_L1) / 4][NNUE_L2][4];
};

static std::unique_ptr<NNUEWeights> g_weights;

static constexpr size_t NNUE_FILE_SIZE =
    12 + sizeof(NNUEWeights::ft_weights) + sizeof(NNUEWeights::ft_biases)
       + sizeof(NNUEWeights::l2_weights) + sizeof(NNUEWeights::l2_biases)
       + sizeof(NNUEWeights::l3_weights) + sizeof(NNUEWeights::l3_bias);

// Parse a whole weight file held in memory.  'name' is only for messages.
static bool load_from_memory(const char* data, size_t size, const char* name) {
    uint32_t magic = 0;
    uint64_t arch_hash = 0;
    if (size >= 12) {
        std::memcpy(&magic, data, 4);
        std::memcpy(&arch_hash, data + 4, 8);
    }
    if (magic != NNUE_MAGIC) {
        std::fprintf(stderr, "nnue_load: bad magic in '%s'\n", name);
        return false;
    }
    if (arch_hash != compute_arch_hash()) {
        std::fprintf(stderr, "nnue_load: architecture mismatch in '%s' — "
                     "built with different network dimensions\n", name);
        return false;
    }
    if (size != NNUE_FILE_SIZE) {
        std::fprintf(stderr, "nnue_load: wrong file size for '%s'\n", name);
        return false;
    }

    auto w = std::make_unique<NNUEWeights>();
    const char* p = data + 12;
    auto take = [&p](void* dst, size_t n) { std::memcpy(dst, p, n); p += n; };
    take(w->ft_weights, sizeof(w->ft_weights));
    take(w->ft_biases,  sizeof(w->ft_biases));
    take(w->l2_weights, sizeof(w->l2_weights));
    take(w->l2_biases,  sizeof(w->l2_biases));
    take(w->l3_weights, sizeof(w->l3_weights));
    take(&w->l3_bias,   sizeof(w->l3_bias));

    for (int i = 0; i < 2 * NNUE_L1; ++i)
        for (int j = 0; j < NNUE_L2; ++j)
            w->l2_t[i / 4][j][i % 4] = w->l2_weights[i][j];
    g_weights = std::move(w);
    return true;
}

extern "C" const char minerva_net_begin[];
extern "C" const char minerva_net_end[];

void nnue_use_builtin() {
    if (!load_from_memory(minerva_net_begin,
                          static_cast<size_t>(minerva_net_end - minerva_net_begin),
                          "built-in network"))
        std::abort();   // the binary was built with a file this code cannot read
}

// Active before main(), so no program has to remember to load it.
[[maybe_unused]] static const bool g_builtin_ready = (nnue_use_builtin(), true);

bool nnue_load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "nnue_load: cannot open '%s'\n", path.c_str());
        return false;
    }
    const std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return load_from_memory(data.data(), data.size(), path.c_str());
}

// Accumulator maintenance
//
// The accumulator for each perspective lives in StateInfo.  make_move records
// the changed pieces ("dirty" list); evaluation then walks back to the nearest
// computed state and applies deltas forward.  If the perspective's own king
// moved on the way (all its features change) or no computed ancestor is close,
// that perspective is rebuilt from scratch.  Compilers auto-vectorise these
// simple int16 loops (NEON on arm64, AVX2 on x86 with -march=native).

static inline int16_t*       acc_of(StateInfo* si, Color c)       { return c == WHITE ? si->acc.white : si->acc.black; }
static inline const int16_t* acc_of(const StateInfo* si, Color c) { return c == WHITE ? si->acc.white : si->acc.black; }

static inline void add_feature(int16_t* acc, int idx) {
    const int16_t* w = g_weights->ft_weights[idx];
    for (int n = 0; n < NNUE_L1; ++n) acc[n] += w[n];
}
static inline void sub_feature(int16_t* acc, int idx) {
    const int16_t* w = g_weights->ft_weights[idx];
    for (int n = 0; n < NNUE_L1; ++n) acc[n] -= w[n];
}

static void refresh_perspective(const Position& pos, Color persp, int16_t* acc) {
    std::memcpy(acc, g_weights->ft_biases, NNUE_L1 * sizeof(int16_t));
    for_each_halfkp_feature(pos, persp, [&](int idx) { add_feature(acc, idx); });
}

// Maximum number of un-computed ancestors we are willing to replay.
static constexpr int MAX_REPLAY = 8;

static void ensure_perspective(const Position& pos, Color c) {
    StateInfo* cur = const_cast<StateInfo*>(pos.state_ptr());
    if (cur->acc_computed[c]) return;

    StateInfo* path[MAX_REPLAY];
    int n = 0;
    bool full_refresh = false;
    const Piece own_king = make_piece(c, KING);

    StateInfo* st = cur;
    while (st && !st->acc_computed[c]) {
        if (n == MAX_REPLAY) { full_refresh = true; break; }
        for (int k = 0; k < st->dirty_n; ++k)
            if (st->dirty_piece[k] == own_king && st->dirty_to[k] != SQ_NONE)
                full_refresh = true;
        if (full_refresh) break;
        path[n++] = st;
        st = st->prev;
    }
    if (!st) full_refresh = true;

    if (full_refresh) {
        refresh_perspective(pos, c, acc_of(cur, c));
        cur->acc_computed[c] = true;
        return;
    }

    // Replay oldest -> newest starting from the computed ancestor 'st'.
    const Square ksq = pos.king_square(c);
    const int16_t* src = acc_of(st, c);
    for (int i = n - 1; i >= 0; --i) {
        StateInfo* s = path[i];
        int16_t* dst = acc_of(s, c);
        if (dst != src) std::memcpy(dst, src, NNUE_L1 * sizeof(int16_t));
        for (int k = 0; k < s->dirty_n; ++k) {
            const Piece pc = s->dirty_piece[k];
            if (type_of(pc) == KING) continue;
            if (s->dirty_from[k] != SQ_NONE)
                sub_feature(dst, halfkp_index(c, ksq, s->dirty_from[k], type_of(pc), color_of(pc)));
            if (s->dirty_to[k] != SQ_NONE)
                add_feature(dst, halfkp_index(c, ksq, s->dirty_to[k], type_of(pc), color_of(pc)));
        }
        s->acc_computed[c] = true;
        src = dst;
    }
}

void nnue_refresh(const Position& pos, NNUEAccumulator& acc) {
    refresh_perspective(pos, WHITE, acc.white);
    refresh_perspective(pos, BLACK, acc.black);
}

// Forward pass: ClippedReLU(L1) -> L2 -> ClippedReLU -> L3.
// Input order is [side to move | other side], and the output is the score from
// the side to move's point of view.
int nnue_forward(const NNUEAccumulator& acc, Color stm) {
    int32_t sums[NNUE_L2];
    const int16_t* us   = (stm == WHITE) ? acc.white : acc.black;
    const int16_t* them = (stm == WHITE) ? acc.black : acc.white;

#ifdef MINERVA_NEON_DOT
    // Clipped ReLU: int16 -> int8 in [0,127] (auto-vectorised).
    alignas(16) int8_t l1[2 * NNUE_L1];
    constexpr int sh = NNUE_FT_SHIFT, rnd = 1 << (sh - 1);
    for (int i = 0; i < NNUE_L1; ++i) {
        l1[i]           = static_cast<int8_t>(std::max<int>(0, std::min<int>((us[i] + rnd) >> sh, 127)));
        l1[NNUE_L1 + i] = static_cast<int8_t>(std::max<int>(0, std::min<int>((them[i] + rnd) >> sh, 127)));
    }

    int32x4_t s[NNUE_L2 / 4];
    for (int q = 0; q < NNUE_L2 / 4; ++q) s[q] = vld1q_s32(g_weights->l2_biases + 4 * q);

    const int32_t* groups = reinterpret_cast<const int32_t*>(l1);
    for (int g = 0; g < (2 * NNUE_L1) / 4; ++g) {
        const int32_t packed = groups[g];
        if (!packed) continue;                       // four zero activations: skip
        const int8x16_t in = vreinterpretq_s8_s32(vdupq_n_s32(packed));
        const int8_t* w = &g_weights->l2_t[g][0][0];
        for (int q = 0; q < NNUE_L2 / 4; ++q)
            s[q] = vdotq_s32(s[q], vld1q_s8(w + 16 * q), in);
    }
    for (int q = 0; q < NNUE_L2 / 4; ++q) vst1q_s32(sums + 4 * q, s[q]);
#else
    for (int j = 0; j < NNUE_L2; ++j) sums[j] = g_weights->l2_biases[j];
    constexpr int sh = NNUE_FT_SHIFT, rnd = 1 << (sh - 1);
    auto accumulate = [&](const int16_t* a, int base) {
        for (int i = 0; i < NNUE_L1; ++i) {
            const int v = std::max(0, std::min((static_cast<int>(a[i]) + rnd) >> sh, 127));
            if (!v) continue;
            const int8_t* w = g_weights->l2_weights[base + i];
            for (int j = 0; j < NNUE_L2; ++j) sums[j] += v * w[j];
        }
    };
    accumulate(us, 0);
    accumulate(them, NNUE_L1);
#endif

    int32_t out = g_weights->l3_bias;
    for (int j = 0; j < NNUE_L2; ++j) {
        const int32_t shifted = (sums[j] + (1 << (NNUE_L2_SHIFT - 1))) >> NNUE_L2_SHIFT;   // round, not floor
        const int32_t l2 = std::max(int32_t(0), std::min(shifted, int32_t(127)));
        out += l2 * g_weights->l3_weights[j];
    }

    return out / NNUE_SCALE;
}

void nnue_prepare_root(const Position& pos) {
    ensure_perspective(pos, WHITE);
    ensure_perspective(pos, BLACK);
}

int nnue_evaluate(const Position& pos) {
    nnue_prepare_root(pos);
    return nnue_forward(pos.state_ptr()->acc, pos.side_to_move());
}

int nnue_evaluate_scratch(const Position& pos) {
    NNUEAccumulator acc;
    nnue_refresh(pos, acc);
    return nnue_forward(acc, pos.side_to_move());
}

void nnue_piece_values(const Position& pos, int32_t out[64]) {
    for (int i = 0; i < 64; ++i) out[i] = INT32_MIN;

    NNUEAccumulator base;
    nnue_refresh(pos, base);
    const Color stm = pos.side_to_move();
    const int full = nnue_forward(base, stm);

    const Square wk = pos.king_square(WHITE), bk = pos.king_square(BLACK);
    for (int c = WHITE; c <= BLACK; ++c) {
        for (int pt = PAWN; pt <= QUEEN; ++pt) {
            for (Bitboard b = pos.pieces(static_cast<Color>(c), static_cast<PieceType>(pt)); b; ) {
                const Square sq = pop_lsb(b);
                NNUEAccumulator acc = base;
                sub_feature(acc.white, halfkp_index(WHITE, wk, sq, static_cast<PieceType>(pt), static_cast<Color>(c)));
                sub_feature(acc.black, halfkp_index(BLACK, bk, sq, static_cast<PieceType>(pt), static_cast<Color>(c)));
                out[sq] = full - nnue_forward(acc, stm);
            }
        }
    }
}

std::string nnue_heatmap(const Position& pos) {
    int32_t v[64];
    nnue_piece_values(pos, v);
    static const char P[] = "PNBRQKpnbrqk.";
    std::string s;
    char buf[32];
    for (int r = 7; r >= 0; --r) {
        s += std::to_string(r + 1) + "  ";
        for (int f = 0; f < 8; ++f) {
            const Square sq = make_square(static_cast<File>(f), static_cast<Rank>(r));
            const Piece p = pos.piece_on(sq);
            if (p == NO_PIECE) { s += "      .  "; continue; }
            if (v[sq] == INT32_MIN) { std::snprintf(buf, sizeof buf, "  %c   --  ", P[p]); s += buf; continue; }
            std::snprintf(buf, sizeof buf, "  %c%+5d ", P[p], v[sq]);
            s += buf;
        }
        s += "\n";
    }
    s += "\n      a        b        c        d        e        f        g        h\n";
    s += "(cp contribution to the side to move; kings not decomposed)\n";
    return s;
}
