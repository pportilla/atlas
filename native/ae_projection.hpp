#pragma once

#include "local_basis.hpp"
#include <json/value.h>

namespace atlas::local {
// The formula assumes an independently proved finite weighted surface germ.
std::optional<mpz_class> finite_surface_length(const Powers& weights, const Powers& degrees);

// Exact test of support away from the closed fibre over a graded parameter pair.
std::optional<Json::Value> ae_projection(const Basis& map, const Powers& weights);
}
