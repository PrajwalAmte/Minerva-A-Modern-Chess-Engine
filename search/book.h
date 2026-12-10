#pragma once

#include "board/position.h"
#include <cstdint>
#include <string>
#include <vector>

// Polyglot (.bin) opening book.

uint64_t polyglot_key(const Position& pos);

class Book {
public:
    // Reads the whole file.  Returns false (and stays empty) on a bad file.
    bool load(const std::string& path);
    void clear() { entries_.clear(); }
    bool loaded() const { return !entries_.empty(); }

    // A legal book move chosen in proportion to its weight, or NULL_MOVE.
    Move probe(const Position& pos) const;

private:
    struct Entry { uint64_t key; uint16_t move; uint16_t weight; };
    std::vector<Entry> entries_;
};
