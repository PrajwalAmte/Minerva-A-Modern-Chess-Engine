#pragma once

struct SearchParams {
    int null_move_min_depth    = 3;
    int null_move_base_R       = 3;
    int lmr_base               = 75;    // × 0.01 → 0.75
    int lmr_divisor            = 225;   // × 0.01 → 2.25
    int futility_margin_per_ply= 100;
    int aspiration_window_init = 25;
    int lmp_base               = 3;
    int see_quiet_margin       = -50;
};

extern SearchParams g_search_params;
