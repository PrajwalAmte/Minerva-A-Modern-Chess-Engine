#include "personality.h"
#include <algorithm>
#include <cctype>

// Global instances
SearchParams g_search_params;
EvalWeights g_eval_weights;

namespace Personality {

static Profile current_profile_ = DEFAULT;

void init() {
    reset_to_defaults();
}

void reset_to_defaults() {
    // SearchParams defaults
    g_search_params.null_move_min_depth = 3;
    g_search_params.null_move_base_R = 3;
    g_search_params.lmr_base = 75;
    g_search_params.lmr_divisor = 225;
    g_search_params.futility_margin_per_ply = 100;
    g_search_params.aspiration_window_init = 25;
    g_search_params.lmp_base = 3;
    g_search_params.see_quiet_margin = -50;
    
    // EvalWeights defaults
    g_eval_weights.material_scale = 100;
    g_eval_weights.pst_scale = 100;
    g_eval_weights.pawn_struct_scale = 100;
    g_eval_weights.mobility_scale = 100;
    g_eval_weights.king_safety_scale = 100;
    g_eval_weights.bishop_pair_bonus = 30;
    g_eval_weights.rook_open_bonus = 20;
    g_eval_weights.rook_semi_bonus = 10;
    g_eval_weights.outpost_bonus = 20;
    g_eval_weights.outpost_def_bonus = 10;
    
    current_profile_ = DEFAULT;
}

void apply_aggressive() {
    reset_to_defaults();
    
    // Aggressive profile emphasizes piece activity over safety
    g_eval_weights.mobility_scale = 130;
    g_eval_weights.pawn_struct_scale = 70;
    g_eval_weights.king_safety_scale = 80;
    
    g_search_params.null_move_base_R = 2;          // Shallower NMP → more aggressive
    g_search_params.aspiration_window_init = 15;   // Tighter windows
    
    current_profile_ = AGGRESSIVE;
}

void apply_positional() {
    reset_to_defaults();
    
    // Positional profile emphasizes structure and long-term planning
    g_eval_weights.pawn_struct_scale = 130;
    g_eval_weights.king_safety_scale = 120;
    g_eval_weights.outpost_bonus = 35;
    
    current_profile_ = POSITIONAL;
}

void apply_defensive() {
    reset_to_defaults();
    
    // Defensive profile emphasizes king safety and material advantage
    g_eval_weights.king_safety_scale = 200;
    g_eval_weights.material_scale = 90;
    g_eval_weights.pawn_struct_scale = 120;
    
    g_search_params.null_move_base_R = 4;  // Deeper NMP → more conservative
    
    current_profile_ = DEFENSIVE;
}

bool load_profile(Profile p) {
    switch (p) {
        case AGGRESSIVE:
            apply_aggressive();
            return true;
        case POSITIONAL:
            apply_positional();
            return true;
        case DEFENSIVE:
            apply_defensive();
            return true;
        case DEFAULT:
            reset_to_defaults();
            return true;
        default:
            return false;
    }
}

bool load_profile_by_name(const std::string& name) {
    std::string lower_name = name;
    std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    
    if (lower_name == "aggressive") {
        return load_profile(AGGRESSIVE);
    } else if (lower_name == "positional") {
        return load_profile(POSITIONAL);
    } else if (lower_name == "defensive") {
        return load_profile(DEFENSIVE);
    } else if (lower_name == "default") {
        return load_profile(DEFAULT);
    }
    
    return false;
}

std::string get_current_profile_name() {
    switch (current_profile_) {
        case AGGRESSIVE: return "Aggressive";
        case POSITIONAL: return "Positional";
        case DEFENSIVE: return "Defensive";
        case DEFAULT: return "Default";
        default: return "Unknown";
    }
}

bool parse_and_apply_toml(const std::string& toml_content) {
    // Simplified TOML parser (not a full implementation)
    // This is a placeholder - a proper implementation would use a TOML library
    // For now, profiles are hardcoded above
    return false;
}

}
