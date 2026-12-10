#pragma once

struct SearchParams {
    int null_move_min_depth    = 3;
    int null_move_base_R       = 2;
    int lmr_base               = 85;    // × 0.01 → 0.85
    int lmr_divisor            = 225;   // × 0.01 → 2.25
    int futility_margin_per_ply= 104;   // percent scale of the reverse-futility margins
    int razor_margin           = 334;
    int probcut_margin         = 142;
    int singular_margin        = 2;     // times depth
    int delta_margin           = 166;   // quiescence per-capture delta
    int aspiration_window_init = 14;
    int lmp_base               = 1;
    int see_quiet_margin       = -25;

    // Style knobs (set by personalities; also UCI options)
    int contempt               = 0;     // cp: draws score -contempt for the root side
    int temperature_bias       = 0;     // cp added to the human-like sampling temperature

    // Feature toggles (UCI spin 0/1) so each technique can be ablation-tested
    // with SPRT without rebuilding.
    int use_null_move          = 1;
    int use_razoring           = 1;
    int use_reverse_futility   = 1;
    int use_probcut            = 1;
    int use_singular           = 1;
    int use_iid                = 1;
    int use_lmr                = 1;
    int use_lmp                = 1;
    int use_see_pruning        = 1;
};

extern SearchParams g_search_params;
