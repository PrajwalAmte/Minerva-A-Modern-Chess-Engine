#pragma once

#include "board/position.h"
#include <string>

// Syzygy endgame tablebases, probed through the Fathom library.

namespace Syzygy {

// Score of a tablebase win at the root; below every mate score, above any eval.
constexpr int WIN_SCORE = 20000;

// 'path' holds .rtbw / .rtbz files.  Returns false if none were found.
bool init(const std::string& path);
void close();

// Largest piece count covered by the loaded tables (0 when none), capped by
// set_limit().
int  max_pieces();
void set_limit(int pieces);

// Win/draw/loss for the side to move: +1, 0 or -1.  False if the position is not
// covered.  Only positions with a zero fifty-move counter and no castling rights
// can be probed.  Thread safe.
bool probe_wdl(const Position& pos, int& wdl);

// Best move at the root by distance-to-zeroing, with its result in 'wdl'.
// NULL_MOVE if not covered.  Not thread safe: call before starting a search.
Move probe_root(const Position& pos, int& wdl);

} // namespace Syzygy
