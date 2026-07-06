#pragma once

struct EvalWeights {
    int material_scale    = 100;   // percentage multiplier
    int pst_scale         = 100;
    int pawn_struct_scale = 100;
    int mobility_scale    = 100;
    int king_safety_scale = 100;
    int bishop_pair_bonus = 30;
    int rook_open_bonus   = 20;
    int rook_semi_bonus   = 10;
    int outpost_bonus     = 20;
    int outpost_def_bonus = 10;
};

extern EvalWeights g_eval_weights;
