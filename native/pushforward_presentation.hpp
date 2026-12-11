#pragma once

#include "local_basis.hpp"

#include <json/json.h>
#include <string>
#include <vector>

namespace atlas::local {

struct PushforwardOptions {
    size_t max_generators = 2000;   // size of the set S of module generators
    size_t max_minors = 20000;      // minors computed for one Fitting ideal
    unsigned fitting_indices = 3;   // F_0 .. F_(fitting_indices - 1)
};

// A presentation matrix over QQ[T_1..T_p] of QQ[x_1..x_n] as a module through
// the polynomial map f = (f_1..f_p), and its first Fitting ideals. A port of
// the global level of FiniteMapGlobal.lib (GlobPushforward, GlobFitting) for
// a regular source. See native/pushforward_presentation.cpp.
Json::Value pushforward_presentation(const Basis& components, const std::vector<std::string>& names,
                                     const PushforwardOptions& options = {});

}  // namespace atlas::local
