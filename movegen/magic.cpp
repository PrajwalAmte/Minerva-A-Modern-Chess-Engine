#include "movegen/magic.h"
#include "movegen/attacks.h"
#include "core/bitboard.h"
#include <random>
#include <cstring>

#ifdef __x86_64__
#include <cpuid.h>
#include <immintrin.h>
// Lets PEXT compile in builds without -mbmi2; only reached after the CPU check.
__attribute__((target("bmi2")))
static inline uint64_t pext64(uint64_t v, uint64_t m) { return _pext_u64(v, m); }
#endif

// Internal types
struct MagicEntry {
    Bitboard  mask;
    uint64_t  magic;
    int       shift;
    Bitboard* attacks;
};

// Attack pool sizes: sum of 2^(popcount(mask)) over all 64 squares.
// Rook masks have 10–12 bits  → total 102400 entries
// Bishop masks have 5–9 bits  → total 5248 entries
static Bitboard rook_table[102400];
static Bitboard bishop_table[5248];

static MagicEntry rook_magics[64];
static MagicEntry bishop_magics[64];

// BMI2/PEXT support detection
namespace Magics {
    bool has_pext = false;
}

// PEXT attack tables (only populated when BMI2 is available)
static Bitboard rook_pext_table[64][4096];
static Bitboard bishop_pext_table[64][512];

// CPU feature detection (x86-64 only)
static bool detect_pext() {
#ifdef __x86_64__
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_max(0, nullptr) >= 7) {
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        return (ebx & (1 << 8)) != 0;  // BMI2 bit
    }
#endif
    return false;
}

// Slow (reference) ray-caster — used only during precomputation
static Bitboard slow_slider(int sq, Bitboard occ, int dr, int df) {
    Bitboard attacks = 0;
    int r = rank_of(static_cast<Square>(sq));
    int f = file_of(static_cast<Square>(sq));
    int nr = r + dr, nf = f + df;
    while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
        Bitboard bit = sq_bb(make_square(static_cast<File>(nf), static_cast<Rank>(nr)));
        attacks |= bit;
        if (occ & bit) break;
        nr += dr; nf += df;
    }
    return attacks;
}

static Bitboard slow_rook(int sq, Bitboard occ) {
    return slow_slider(sq, occ,  1,  0) | slow_slider(sq, occ, -1,  0)
         | slow_slider(sq, occ,  0,  1) | slow_slider(sq, occ,  0, -1);
}

static Bitboard slow_bishop(int sq, Bitboard occ) {
    return slow_slider(sq, occ,  1,  1) | slow_slider(sq, occ,  1, -1)
         | slow_slider(sq, occ, -1,  1) | slow_slider(sq, occ, -1, -1);
}

// Relevant occupancy masks (edges excluded — they don't affect attack extent)
static Bitboard make_rook_mask(int sq) {
    int r = rank_of(static_cast<Square>(sq));
    int f = file_of(static_cast<Square>(sq));
    Bitboard m = 0;
    for (int nr = r+1; nr <= 6; ++nr) m |= sq_bb(make_square(static_cast<File>(f), static_cast<Rank>(nr)));
    for (int nr = r-1; nr >= 1; --nr) m |= sq_bb(make_square(static_cast<File>(f), static_cast<Rank>(nr)));
    for (int nf = f+1; nf <= 6; ++nf) m |= sq_bb(make_square(static_cast<File>(nf), static_cast<Rank>(r)));
    for (int nf = f-1; nf >= 1; --nf) m |= sq_bb(make_square(static_cast<File>(nf), static_cast<Rank>(r)));
    return m;
}

static Bitboard make_bishop_mask(int sq) {
    int r = rank_of(static_cast<Square>(sq));
    int f = file_of(static_cast<Square>(sq));
    Bitboard m = 0;
    for (int nr=r+1, nf=f+1; nr<=6 && nf<=6; ++nr, ++nf)
        m |= sq_bb(make_square(static_cast<File>(nf), static_cast<Rank>(nr)));
    for (int nr=r+1, nf=f-1; nr<=6 && nf>=1; ++nr, --nf)
        m |= sq_bb(make_square(static_cast<File>(nf), static_cast<Rank>(nr)));
    for (int nr=r-1, nf=f+1; nr>=1 && nf<=6; --nr, ++nf)
        m |= sq_bb(make_square(static_cast<File>(nf), static_cast<Rank>(nr)));
    for (int nr=r-1, nf=f-1; nr>=1 && nf>=1; --nr, --nf)
        m |= sq_bb(make_square(static_cast<File>(nf), static_cast<Rank>(nr)));
    return m;
}

// Runtime magic-finder — tries sparse random uint64 values until a perfect
// hash is found for this square. Typical startup cost: < 50 ms total.
static std::mt19937_64 rng_magic(0xCAFEBABEDEADBEEFULL);

static uint64_t sparse_random() {
    return rng_magic() & rng_magic() & rng_magic();
}

static void build_magic(int sq, bool is_rook, MagicEntry& entry, Bitboard* pool) {
    Bitboard mask = is_rook ? make_rook_mask(sq) : make_bishop_mask(sq);
    int bits  = popcount(mask);
    int shift = 64 - bits;
    int size  = 1 << bits;

    // Enumerate all subset occupancies and their reference attacks.
    Bitboard occs[4096];
    Bitboard atks[4096];
    int n = 0;
    Bitboard occ = 0;
    do {
        occs[n] = occ;
        atks[n] = is_rook ? slow_rook(sq, occ) : slow_bishop(sq, occ);
        ++n;
        occ = (occ - 1) & mask;   // Carry-Rippler subset enumeration
    } while (occ);

    // Try random magic candidates until we find a collision-free hash.
    Bitboard used[4096];
    for (;;) {
        uint64_t magic = sparse_random();
        // Quick filter: upper 8 bits of mask*magic should have ≥6 set bits.
        if (popcount((mask * magic) >> 56) < 6) continue;

        std::memset(used, 0, sizeof(Bitboard) * size);
        bool ok = true;
        for (int i = 0; i < n && ok; ++i) {
            int idx = static_cast<int>((occs[i] * magic) >> shift);
            if      (!used[idx])           used[idx] = atks[i];
            else if (used[idx] != atks[i]) ok = false;
        }
        if (!ok) continue;

        // Found a valid magic — commit to the shared pool.
        entry.mask    = mask;
        entry.magic   = magic;
        entry.shift   = shift;
        entry.attacks = pool;
        std::memcpy(pool, used, sizeof(Bitboard) * size);
        return;
    }
}

// Public Attacks namespace (declared in attacks.h)
namespace Attacks {

Bitboard pawn_attacks[2][64];
Bitboard knight_attacks[64];
Bitboard king_attacks[64];

void init() {
    for (int sq = 0; sq < 64; ++sq) {
        Bitboard b = sq_bb(static_cast<Square>(sq));

        pawn_attacks[WHITE][sq] = shift_nw(b) | shift_ne(b);
        pawn_attacks[BLACK][sq] = shift_sw(b) | shift_se(b);

        knight_attacks[sq] =
            ((b << 17) & ~BB_FILE_A) |
            ((b << 15) & ~BB_FILE_H) |
            ((b << 10) & ~(BB_FILE_A | BB_FILE_B)) |
            ((b <<  6) & ~(BB_FILE_G | BB_FILE_H)) |
            ((b >> 17) & ~BB_FILE_H) |
            ((b >> 15) & ~BB_FILE_A) |
            ((b >> 10) & ~(BB_FILE_G | BB_FILE_H)) |
            ((b >>  6) & ~(BB_FILE_A | BB_FILE_B));

        king_attacks[sq] =
            shift_n(b)  | shift_s(b)  | shift_e(b)  | shift_w(b) |
            shift_ne(b) | shift_nw(b) | shift_se(b) | shift_sw(b);
    }
}

Bitboard bishop_attacks(Square sq, Bitboard occupancy) {
#ifdef __x86_64__
    if (Magics::has_pext) {
        const MagicEntry& e = bishop_magics[sq];
        unsigned idx = pext64(occupancy, e.mask);
        return bishop_pext_table[sq][idx];
    }
#endif
    const MagicEntry& e = bishop_magics[sq];
    return e.attacks[((occupancy & e.mask) * e.magic) >> e.shift];
}

Bitboard rook_attacks(Square sq, Bitboard occupancy) {
#ifdef __x86_64__
    if (Magics::has_pext) {
        const MagicEntry& e = rook_magics[sq];
        unsigned idx = pext64(occupancy, e.mask);
        return rook_pext_table[sq][idx];
    }
#endif
    const MagicEntry& e = rook_magics[sq];
    return e.attacks[((occupancy & e.mask) * e.magic) >> e.shift];
}

} // namespace Attacks

// Magics::init — call once at engine startup before move generation
namespace Magics {

void init() {
    // Detect BMI2/PEXT support
    has_pext = detect_pext();
    
    // Always build magic tables (needed for non-x86 or when PEXT unavailable)
    int roff = 0, boff = 0;
    for (int sq = 0; sq < 64; ++sq) {
        build_magic(sq, true,  rook_magics[sq],   rook_table   + roff);
        roff += 1 << popcount(make_rook_mask(sq));

        build_magic(sq, false, bishop_magics[sq], bishop_table + boff);
        boff += 1 << popcount(make_bishop_mask(sq));
    }
    
    // If BMI2 available, build PEXT tables
    if (has_pext) {
        for (int sq = 0; sq < 64; ++sq) {
            Bitboard rook_mask = rook_magics[sq].mask;
            Bitboard bishop_mask = bishop_magics[sq].mask;
            
            // Enumerate all subset occupancies for rook
            Bitboard occ = 0;
            do {
#ifdef __x86_64__
                unsigned idx = pext64(occ, rook_mask);
                rook_pext_table[sq][idx] = slow_rook(sq, occ);
#endif
                occ = (occ - 1) & rook_mask;
            } while (occ);
            
            // Enumerate all subset occupancies for bishop
            occ = 0;
            do {
#ifdef __x86_64__
                unsigned idx = pext64(occ, bishop_mask);
                bishop_pext_table[sq][idx] = slow_bishop(sq, occ);
#endif
                occ = (occ - 1) & bishop_mask;
            } while (occ);
        }
    }
    
    Attacks::init();
}

} // namespace Magics
