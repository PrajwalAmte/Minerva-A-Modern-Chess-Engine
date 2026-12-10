#include "catch_amalgamated.hpp"
#include "board/position.h"
#include "movegen/magic.h"
#include "core/zobrist.h"
#include "search/book.h"
#include "search/search.h"
#include "search/syzygy.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

static void init_tables() {
    static const bool done = [] { Zobrist::init(); Magics::init(); return true; }();
    (void)done;
}

static uint64_t key_of(const char* fen) {
    init_tables();
    StateInfo si;
    Position pos;
    pos.set(fen, si);
    return polyglot_key(pos);
}

// Reference keys from the Polyglot book format description.
TEST_CASE("book: polyglot keys match the published examples", "[book]") {
    CHECK(key_of("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1") == 0x463b96181691fc9cULL);
    CHECK(key_of("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1") == 0x823c9b50fd114196ULL);
    CHECK(key_of("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2") == 0x0756b94461c50fb0ULL);
    CHECK(key_of("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3") == 0x22a48b5a8e47ff78ULL);
    CHECK(key_of("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPPKPPP/RNBQ1BNR b kq - 0 3") == 0x652a607ca3f242c1ULL);
    CHECK(key_of("rnbqkbnr/p1pppppp/8/8/PpP4P/8/1P1PPPP1/RNBQKBNR b KQkq c3 0 3") == 0x3c8123ea7b067637ULL);
}

TEST_CASE("book: load and probe, including castling encoding", "[book]") {
    init_tables();
    StateInfo si;
    Position pos;
    pos.set("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", si);

    const std::string path = (std::filesystem::temp_directory_path() / "minerva_test_book.bin").string();
    {
        std::ofstream f(path, std::ios::binary);
        const uint64_t key  = polyglot_key(pos);
        const uint16_t move = (4 << 6) | 7;          // e1 "takes" h1 = O-O
        for (int i = 7; i >= 0; --i) f.put(static_cast<char>(key >> (8 * i)));
        f.put(static_cast<char>(move >> 8)); f.put(static_cast<char>(move));
        f.put(0); f.put(10);                          // weight
        for (int i = 0; i < 4; ++i) f.put(0);         // learn
    }
    Book book;
    REQUIRE(book.load(path));
    const Move m = book.probe(pos);
    REQUIRE(m.is_valid());
    CHECK(move_to_uci(m) == "e1g1");
    std::remove(path.c_str());
}

// Needs tables: set MINERVA_SYZYGY to the directory.
TEST_CASE("syzygy: known endgames", "[syzygy]") {
    init_tables();
    const char* dir = std::getenv("MINERVA_SYZYGY");
    if (!dir) { WARN("MINERVA_SYZYGY not set - skipping"); return; }
    REQUIRE(Syzygy::init(dir));

    auto wdl_of = [](const char* fen) {
        StateInfo si;
        Position pos;
        pos.set(fen, si);
        int wdl = 99;
        REQUIRE(Syzygy::probe_wdl(pos, wdl));
        return wdl;
    };
    CHECK(wdl_of("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1") ==  1);   // KQ v K
    CHECK(wdl_of("4k3/8/8/8/8/8/8/Q3K3 b - - 0 1") == -1);
    CHECK(wdl_of("4k3/8/8/8/8/8/8/B3K3 w - - 0 1") ==  0);   // lone bishop
    CHECK(wdl_of("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1") == 1);   // king ahead of pawn

    // The root move must keep the win.
    StateInfo si, next;
    Position pos;
    pos.set("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", si);
    int wdl = 0;
    const Move m = Syzygy::probe_root(pos, wdl);
    REQUIRE(m.is_valid());
    CHECK(wdl == 1);
    pos.make_move(m, next);
    Syzygy::close();
}
