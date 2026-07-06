#include "book.h"
#include "../movegen/movegen.h"
#include <algorithm>
#include <random>

namespace Book {

PolyglotBook g_book;
bool g_use_own_book = true;
std::string g_book_file = "";

PolyglotBook::~PolyglotBook() {
    close();
}

void PolyglotBook::close() {
    if (file_.is_open()) {
        file_.close();
    }
    is_open_ = false;
}

bool PolyglotBook::load(const std::string& path) {
    close();
    
    if (path.empty()) {
        return false;
    }
    
    file_.open(path, std::ios::binary);
    if (!file_.is_open()) {
        return false;
    }
    
    is_open_ = true;
    return true;
}

std::vector<BookEntry> PolyglotBook::find_entries(uint64_t key) {
    std::vector<BookEntry> entries;
    
    if (!is_open_) {
        return entries;
    }
    
    file_.seekg(0, std::ios::end);
    size_t file_size = file_.tellg();
    size_t num_entries = file_size / sizeof(BookEntry);
    
    size_t left = 0;
    size_t right = num_entries;
    
    while (left < right) {
        size_t mid = (left + right) / 2;
        file_.seekg(mid * sizeof(BookEntry));
        
        BookEntry entry;
        file_.read(reinterpret_cast<char*>(&entry), sizeof(BookEntry));
        
        uint64_t entry_key = __builtin_bswap64(entry.key);
        
        if (entry_key < key) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    
    file_.seekg(left * sizeof(BookEntry));
    while (left < num_entries) {
        BookEntry entry;
        file_.read(reinterpret_cast<char*>(&entry), sizeof(BookEntry));
        
        uint64_t entry_key = __builtin_bswap64(entry.key);
        if (entry_key != key) {
            break;
        }
        
        entry.move = __builtin_bswap16(entry.move);
        entry.weight = __builtin_bswap16(entry.weight);
        entry.learn = __builtin_bswap32(entry.learn);
        
        entries.push_back(entry);
        ++left;
    }
    
    return entries;
}

Move PolyglotBook::decode_move(const Position& pos, uint16_t encoded) {
    int from = (encoded >> 6) & 0x3F;
    int to = encoded & 0x3F;
    int promo = (encoded >> 12) & 0x7;
    
    MoveList moves;
    generate_legal(pos, moves);
    
    for (int i = 0; i < moves.size; ++i) {
        Move m = moves.moves[i];
        if (m.from() == from && m.to() == to) {
            if (promo > 0) {
                PieceType expected_promo = static_cast<PieceType>(KNIGHT + promo - 1);
                if (m.is_promotion() && m.promotion_piece() == expected_promo) {
                    return m;
                }
            } else {
                if (!m.is_promotion()) {
                    return m;
                }
            }
        }
    }
    
    return NULL_MOVE;
}

Move PolyglotBook::probe(const Position& pos, bool random) {
    if (!is_open_) {
        return NULL_MOVE;
    }
    
    uint64_t key = pos.hash();
    auto entries = find_entries(key);
    
    if (entries.empty()) {
        return NULL_MOVE;
    }
    
    if (random) {
        uint32_t total_weight = 0;
        for (const auto& e : entries) {
            total_weight += e.weight;
        }
        
        if (total_weight == 0) {
            return decode_move(pos, entries[0].move);
        }
        
        static std::random_device rd;
        static std::mt19937 gen(rd());
        std::uniform_int_distribution<uint32_t> dist(0, total_weight - 1);
        uint32_t choice = dist(gen);
        
        uint32_t sum = 0;
        for (const auto& e : entries) {
            sum += e.weight;
            if (sum > choice) {
                return decode_move(pos, e.move);
            }
        }
    }
    
    auto best = std::max_element(entries.begin(), entries.end(),
        [](const BookEntry& a, const BookEntry& b) {
            return a.weight < b.weight;
        });
    
    return decode_move(pos, best->move);
}

}
