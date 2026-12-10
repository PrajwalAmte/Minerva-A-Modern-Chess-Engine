#include "personality.h"
#include <algorithm>
#include <cctype>

// Global instances
SearchParams g_search_params;

namespace Personality {

static Profile current_profile_ = DEFAULT;

void init() {
    reset_to_defaults();
}

void reset_to_defaults() {
    // SearchParams defaults
    g_search_params.null_move_min_depth = 3;
    g_search_params.null_move_base_R = 2;
    g_search_params.lmr_base = 85;
    g_search_params.lmr_divisor = 225;
    g_search_params.futility_margin_per_ply = 104;
    g_search_params.razor_margin = 334;
    g_search_params.probcut_margin = 142;
    g_search_params.singular_margin = 2;
    g_search_params.delta_margin = 166;
    g_search_params.aspiration_window_init = 14;
    g_search_params.lmp_base = 1;
    g_search_params.see_quiet_margin = -25;
    g_search_params.contempt = 0;
    g_search_params.temperature_bias = 0;
    
    g_style = StyleWeights{};
    
    current_profile_ = DEFAULT;
}

void apply_aggressive() {
    reset_to_defaults();
    
    // Aggressive profile emphasizes piece activity over safety
    g_style.mobility = 30;
    g_style.pawn_struct = -30;
    g_style.king_safety = -20;
    
    g_search_params.contempt = 25;                 // Avoid draws: play on for a win
    g_search_params.temperature_bias = 10;         // Wider move sampling at low Skill
    
    current_profile_ = AGGRESSIVE;
}

void apply_positional() {
    reset_to_defaults();
    
    // Positional profile emphasizes structure and long-term planning
    g_style.pawn_struct = 30;
    g_style.king_safety = 20;
    g_style.outposts = 75;
    g_search_params.contempt = 5;
    
    current_profile_ = POSITIONAL;
}

void apply_defensive() {
    reset_to_defaults();
    
    // Defensive profile emphasizes king safety and a willingness to draw.  Match
    // results: deeper null-move pruning (R=4) alone cost 51 Elo, contempt -15 cost
    // 21 and a 10% material discount cost 23, so those are milder or absent.
    g_style.king_safety = 100;
    g_style.pawn_struct = 20;
    g_style.material = -5;
    
    g_search_params.contempt = -8;         // Happy to take a draw
    g_search_params.temperature_bias = -5; // Steadier move choice at low Skill
    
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

}
