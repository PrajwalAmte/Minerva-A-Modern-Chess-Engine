#pragma once

#include "search_params.h"
#include "../eval/eval_weights.h"
#include <string>

namespace Personality {

enum Profile {
    DEFAULT,
    AGGRESSIVE,
    POSITIONAL,
    DEFENSIVE
};

// Initialize with default profile
void init();

// Load a specific profile (resets to defaults first, then applies overrides)
bool load_profile(Profile p);
bool load_profile_by_name(const std::string& name);

// Get current profile name
std::string get_current_profile_name();

// Parse and apply TOML profile (simplified parser - just key=value pairs)
bool parse_and_apply_toml(const std::string& toml_content);

// Apply specific profile presets (hardcoded)
void apply_aggressive();
void apply_positional();
void apply_defensive();
void reset_to_defaults();

}
