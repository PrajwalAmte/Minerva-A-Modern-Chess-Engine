#pragma once

#include "../board/position.h"
#include <string>

namespace Syzygy {

constexpr int TB_LOSS = -2;
constexpr int TB_DRAW = 0;
constexpr int TB_WIN = 2;

bool init(const std::string& path);
void close();
bool is_initialized();

int probe_wdl(const Position& pos);
int probe_dtz(const Position& pos);
Move probe_root(const Position& pos);

extern int g_probe_depth;
extern int g_probe_limit;
extern std::string g_syzygy_path;

}
