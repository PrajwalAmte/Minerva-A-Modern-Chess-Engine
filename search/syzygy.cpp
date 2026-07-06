#include "syzygy.h"
#include <iostream>

namespace Syzygy {

int g_probe_depth = 1;
int g_probe_limit = 7;
std::string g_syzygy_path = "";

static bool initialized_ = false;

bool init(const std::string& path) {
    if (path.empty()) {
        return false;
    }
    
    g_syzygy_path = path;
    
    // TODO: Initialize Fathom library with tb_init(path.c_str())
    // For now, this is a stub implementation
    std::cout << "info string Syzygy tablebase support is not yet linked (Fathom required)\n";
    
    initialized_ = false;
    return false;
}

void close() {
    // TODO: Call tb_free() when Fathom is integrated
    initialized_ = false;
    g_syzygy_path = "";
}

bool is_initialized() {
    return initialized_;
}

int probe_wdl(const Position& pos) {
    if (!initialized_) {
        return TB_DRAW;
    }
    
    // TODO: Call Fathom's tb_probe_wdl()
    // Count pieces and probe WDL tablebase
    // Return TB_WIN, TB_DRAW, or TB_LOSS
    
    return TB_DRAW;
}

int probe_dtz(const Position& pos) {
    if (!initialized_) {
        return 0;
    }
    
    // TODO: Call Fathom's tb_probe_root()
    // Get distance to zeroing move (DTZ)
    
    return 0;
}

Move probe_root(const Position& pos) {
    if (!initialized_) {
        return NULL_MOVE;
    }
    
    // TODO: Call Fathom's tb_probe_root() to get best move from tablebase
    // This should return the optimal move in tablebase positions
    
    return NULL_MOVE;
}

}
