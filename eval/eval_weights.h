#pragma once

// How strongly a personality leans on each positional term, in percent of that
// term added to the network's score.  Negative values play the term down.
// All zero (Default) leaves the network's score untouched.
struct StyleWeights {
    int material    = 0;
    int pawn_struct = 0;
    int mobility    = 0;
    int king_safety = 0;
    int outposts    = 0;
};

extern StyleWeights g_style;
