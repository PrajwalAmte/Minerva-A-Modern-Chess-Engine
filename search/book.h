#pragma once

#include "../board/position.h"
#include <string>
#include <fstream>
#include <vector>

namespace Book {

struct BookEntry {
    uint64_t key;
    uint16_t move;
    uint16_t weight;
    uint32_t learn;
};

class PolyglotBook {
public:
    PolyglotBook() = default;
    ~PolyglotBook();

    bool load(const std::string& path);
    void close();
    Move probe(const Position& pos, bool random = true);

private:
    std::ifstream file_;
    bool is_open_{false};
    
    std::vector<BookEntry> find_entries(uint64_t key);
    Move decode_move(const Position& pos, uint16_t encoded);
};

extern PolyglotBook g_book;
extern bool g_use_own_book;
extern std::string g_book_file;

}
