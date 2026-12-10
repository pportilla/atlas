#pragma once
#include "local_basis.hpp"
#include <json/value.h>

namespace atlas::local {
// Filter the tangent module of a plane-to-space germ by homogeneous
// divisors of its Jacobian rows. Return only certified finite lengths.
std::optional<Json::Value> ae_filtered_surface(const Basis& map);
}
