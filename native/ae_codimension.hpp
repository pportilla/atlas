#pragma once

#include "local_basis.hpp"
#include <json/value.h>

namespace atlas::local {

// Extended right-left codimension of a polynomial map germ (QQ^n,0) -> (QQ^p,0).
Json::Value ae_codimension(const Basis& components, const std::vector<std::string>& names);

// Optional graded presentation for a split map with quadratic outputs.
std::optional<Json::Value> ae_quadratic(const Basis& components, unsigned variables);

// Internal certificate. The caller has proved m^k M is contained in (f) M.
// Compare consecutive target-adic lengths at t and t+1.
std::optional<Json::Value> ae_target_adic(const Basis& components, unsigned variables,
                                        unsigned k, unsigned t);

}
