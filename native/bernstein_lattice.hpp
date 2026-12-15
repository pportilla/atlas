#pragma once

#include "rational_sparse_json.hpp"
#include <optional>

namespace atlas::bernstein {

// Complete local polynomial for a certified isolated critical point.
// A declined finite jet or lattice computation leaves the general
// Weyl elimination available.
using RootOrders = std::map<sparse_json::Q, sparse_json::Z>;
std::optional<RootOrders> isolated_roots(const sparse_json::Terms& f, const sparse_json::Row& point,
                                         bool point_quotient = false);

} // namespace atlas::bernstein
