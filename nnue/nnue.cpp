#include "nnue/nnue.h"
#include "nnue/features.h"
#include "core/bitboard.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>

#ifdef __x86_64__
#include <cpuid.h>
#include <immintrin.h>
#endif

// Binary weight file format
//   Offset  Bytes   Field
//   0       4       Magic 0x4D4E5545 ("MNUE")
//   4       4       Version 1
//   8       8       arch_hash (FNV-1a over architecture constants)
//   16      ...     ft_weights  [NNUE_FT_IN][NNUE_L1]  int16
//   +       ...     ft_biases   [NNUE_L1]               int16
//   +       ...     l2_weights  [2*NNUE_L1][NNUE_L2]   int8
//   +       ...     l2_biases   [NNUE_L2]               int32
//   +       ...     l3_weights  [NNUE_L2]               int8
//   +       4       l3_bias                             int32

static constexpr uint32_t NNUE_MAGIC   = 0x4D4E5545u;
static constexpr uint32_t NNUE_VERSION = 1u;

// Runtime AVX2 detection flag
static bool has_avx2 = false;

// Detect AVX2 support (x86-64 only)
static bool detect_avx2() {
#ifdef __x86_64__
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_max(0, nullptr) >= 7) {
        __cpuid_count(1, 0, eax, ebx, ecx, edx);
        return (ecx & (1 << 28)) != 0;  // AVX2 bit
    }
#endif
    return false;
}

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
    mix(static_cast<uint64_t>(NNUE_SCALE));
    return h;
}

// Weights are heap-allocated when a file is loaded.
// The struct is private to this translation unit.
struct NNUEWeights {
    int16_t ft_weights[NNUE_FT_IN][NNUE_L1];   // 40960 × 512 × 2 ≈ 40 MB
    int16_t ft_biases[NNUE_L1];
    int8_t  l2_weights[2 * NNUE_L1][NNUE_L2];
    int32_t l2_biases[NNUE_L2];
    int8_t  l3_weights[NNUE_L2];
    int32_t l3_bias;
};

static NNUEWeights* g_weights = nullptr;

bool nnue_loaded() { return g_weights != nullptr; }

void nnue_free() {
    delete g_weights;
    g_weights = nullptr;
}

bool nnue_load(const std::string& path) {
    // Detect AVX2 on first load
    static bool detected = false;
    if (!detected) {
        has_avx2 = detect_avx2();
        detected = true;
    }
    
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "nnue_load: cannot open '%s'\n", path.c_str());
        return false;
    }

    uint32_t magic = 0, version = 0;
    uint64_t arch_hash = 0;

    f.read(reinterpret_cast<char*>(&magic),     4);
    f.read(reinterpret_cast<char*>(&version),   4);
    f.read(reinterpret_cast<char*>(&arch_hash), 8);

    if (magic != NNUE_MAGIC) {
        std::fprintf(stderr, "nnue_load: bad magic in '%s'\n", path.c_str());
        return false;
    }
    if (version != NNUE_VERSION) {
        std::fprintf(stderr, "nnue_load: version mismatch (file=%u expected=%u)\n",
                     version, NNUE_VERSION);
        return false;
    }
    if (arch_hash != compute_arch_hash()) {
        std::fprintf(stderr, "nnue_load: architecture mismatch — "
                     "weight file was built with different network dimensions\n");
        return false;
    }

    nnue_free();
    g_weights = new NNUEWeights;

    f.read(reinterpret_cast<char*>(g_weights->ft_weights),
           static_cast<std::streamsize>(sizeof(g_weights->ft_weights)));
    f.read(reinterpret_cast<char*>(g_weights->ft_biases),
           static_cast<std::streamsize>(sizeof(g_weights->ft_biases)));
    f.read(reinterpret_cast<char*>(g_weights->l2_weights),
           static_cast<std::streamsize>(sizeof(g_weights->l2_weights)));
    f.read(reinterpret_cast<char*>(g_weights->l2_biases),
           static_cast<std::streamsize>(sizeof(g_weights->l2_biases)));
    f.read(reinterpret_cast<char*>(g_weights->l3_weights),
           static_cast<std::streamsize>(sizeof(g_weights->l3_weights)));
    f.read(reinterpret_cast<char*>(&g_weights->l3_bias),
           static_cast<std::streamsize>(sizeof(g_weights->l3_bias)));

    if (!f) {
        std::fprintf(stderr, "nnue_load: truncated file '%s'\n", path.c_str());
        nnue_free();
        return false;
    }
    return true;
}

// AVX2-optimized accumulator refresh
#ifdef __x86_64__
static void nnue_refresh_avx2(const Position& pos, NNUEAccumulator& acc) {
    // Seed with biases using AVX2
    constexpr int CHUNKS = NNUE_L1 / 16;  // 512 / 16 = 32 chunks
    for (int i = 0; i < CHUNKS; ++i) {
        __m256i bias = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&g_weights->ft_biases[i * 16]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc.white[i * 16]), bias);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc.black[i * 16]), bias);
    }

    const Square wksq = pos.king_square(WHITE);
    const Square bksq = pos.king_square(BLACK);

    for (int c = WHITE; c <= BLACK; ++c) {
        const Color col = static_cast<Color>(c);
        for (int pt = PAWN; pt <= QUEEN; ++pt) {
            const PieceType ptype = static_cast<PieceType>(pt);
            for (Bitboard b = pos.pieces(col, ptype); b; ) {
                const Square sq = pop_lsb(b);

                const int wi = halfkp_index(WHITE, wksq, sq, ptype, col);
                const int bi = halfkp_index(BLACK, bksq, sq, ptype, col);

                const int16_t* wcol = g_weights->ft_weights[wi];
                const int16_t* bcol = g_weights->ft_weights[bi];

                // Add weight columns using AVX2 (16 int16 per 256-bit register)
                for (int i = 0; i < CHUNKS; ++i) {
                    __m256i wacc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc.white[i * 16]));
                    __m256i ww   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&wcol[i * 16]));
                    wacc = _mm256_add_epi16(wacc, ww);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc.white[i * 16]), wacc);

                    __m256i bacc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc.black[i * 16]));
                    __m256i bw   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&bcol[i * 16]));
                    bacc = _mm256_add_epi16(bacc, bw);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc.black[i * 16]), bacc);
                }
            }
        }
    }
}
#endif

// Build the L1 accumulator from scratch.
// Initialises both perspectives with FT biases, then adds the FT weight column
// for every non-king piece on the board.
void nnue_refresh(const Position& pos, NNUEAccumulator& acc) {
#ifdef __x86_64__
    if (has_avx2) {
        nnue_refresh_avx2(pos, acc);
        return;
    }
#endif
    // Scalar fallback
    // Seed with biases
    std::memcpy(acc.white, g_weights->ft_biases, NNUE_L1 * sizeof(int16_t));
    std::memcpy(acc.black, g_weights->ft_biases, NNUE_L1 * sizeof(int16_t));

    const Square wksq = pos.king_square(WHITE);
    const Square bksq = pos.king_square(BLACK);

    for (int c = WHITE; c <= BLACK; ++c) {
        const Color col = static_cast<Color>(c);
        for (int pt = PAWN; pt <= QUEEN; ++pt) {
            const PieceType ptype = static_cast<PieceType>(pt);
            for (Bitboard b = pos.pieces(col, ptype); b; ) {
                const Square sq = pop_lsb(b);

                const int wi = halfkp_index(WHITE, wksq, sq, ptype, col);
                const int bi = halfkp_index(BLACK, bksq, sq, ptype, col);

                const int16_t* wcol = g_weights->ft_weights[wi];
                const int16_t* bcol = g_weights->ft_weights[bi];

                for (int n = 0; n < NNUE_L1; ++n) acc.white[n] += wcol[n];
                for (int n = 0; n < NNUE_L1; ++n) acc.black[n] += bcol[n];
            }
        }
    }
}

// Forward pass: ClippedReLU(L1) → L2 → ClippedReLU → L3.
// Input order is always [white | black] to match the training convention
// (model trained with White-perspective output).  The raw score is negated
// for Black-to-move so the caller receives a stm-perspective result.
int nnue_forward(const NNUEAccumulator& acc, Color stm) {
    // Always use [white | black] — mirrors the training-time concatenation.
    const int16_t* first  = acc.white;
    const int16_t* second = acc.black;

    int8_t l1[2 * NNUE_L1];
    for (int i = 0; i < NNUE_L1; ++i) {
        int val = static_cast<int>(first[i]);
        l1[i] = static_cast<int8_t>(std::max(0, std::min(val, 127)));
    }
    for (int i = 0; i < NNUE_L1; ++i) {
        int val = static_cast<int>(second[i]);
        l1[NNUE_L1 + i] = static_cast<int8_t>(std::max(0, std::min(val, 127)));
    }

    // L2: int8 × int8 → int32 accumulation, ClippedReLU with NNUE_L2_SHIFT.
    int8_t l2[NNUE_L2];
    for (int j = 0; j < NNUE_L2; ++j) {
        int32_t sum = g_weights->l2_biases[j];
        for (int i = 0; i < 2 * NNUE_L1; ++i)
            sum += static_cast<int32_t>(l1[i]) * g_weights->l2_weights[i][j];
        int32_t shifted = sum >> NNUE_L2_SHIFT;
        l2[j] = static_cast<int8_t>(std::max(int32_t(0), std::min(shifted, int32_t(127))));
    }

    // L3: dot product → int32, scale to centipawns.
    int32_t out = g_weights->l3_bias;
    for (int i = 0; i < NNUE_L2; ++i)
        out += static_cast<int32_t>(l2[i]) * g_weights->l3_weights[i];

    const int white_score = out / NNUE_SCALE;
    return (stm == WHITE) ? white_score : -white_score;
}

int nnue_evaluate(const Position& pos) {
    NNUEAccumulator acc;
    nnue_refresh(pos, acc);
    return nnue_forward(acc, pos.side_to_move());
}
