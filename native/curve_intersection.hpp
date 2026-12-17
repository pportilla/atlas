#pragma once

#include "local_basis.hpp"
#include <optional>

namespace atlas::surface {
// Order along a smooth prime curve, and intersection length of the
// remaining divisor with the curve on the owned part of this chart.
struct Intersection {
    mpz_class order, length;
};
std::optional<Intersection> intersect_pullback(size_t width, const local::Basis &surface,
                                               const local::Basis &curve, const local::Polynomial &function,
                                               const local::Basis &owned,
                                               const std::vector<local::Basis> &removed);
} // namespace atlas::surface
