#pragma once

#include "rational_sparse_json.hpp"
#include <map>
#include <optional>
#include <vector>

namespace atlas::bernstein {

// Complete local polynomial for a certified isolated critical point.
// A declined finite jet or lattice computation leaves the general
// Weyl elimination available.
using RootOrders = std::map<sparse_json::Q, sparse_json::Z>;
std::optional<RootOrders> isolated_roots(const sparse_json::Terms& f, const sparse_json::Row& point,
                                         bool point_quotient = false);

// The relative computation uses a finite transverse Jacobian algebra
// over the local ring of a line. Its certificates are independent of
// the isolated computation.
std::optional<RootOrders> relative_roots(const sparse_json::Terms& f, const sparse_json::Row& point,
                                         bool point_quotient = false);

// An action carrying all local reduced Bernstein roots. The dimension
// bounds the totient of each denominator by monodromy conjugacy.
using ResidueColumns = std::vector<std::map<int,sparse_json::Q>>;
std::optional<RootOrders> residue_orders(const ResidueColumns& columns);

} // namespace atlas::bernstein
