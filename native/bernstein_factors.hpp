#pragma once

#include "rational_sparse_json.hpp"

namespace atlas::bernstein {

struct Germ {
    sparse_json::Terms f;
    sparse_json::Row point;
    // The local equation in this block is f^power up to a unit.
    unsigned long power = 1;
};

// Discard local units and split off independent linear coordinate systems.
// An empty list declines the optimization, leaving direct Weyl elimination.
std::vector<Germ> independent_factors(const sparse_json::Terms& f, const sparse_json::Row& point);
void pair_squares(sparse_json::Terms& f, const sparse_json::Row& point);
// The rows and the equation are assumed to vanish at the point.
bool spans_point_ideal(const sparse_json::Terms& f, const std::vector<sparse_json::Terms>& generators,
                       const sparse_json::Row& point);
bool is_unit(const sparse_json::Terms& f, const sparse_json::Row& point);
mpq_class rational_power(mpq_class base, mpz_class exponent);

} // namespace atlas::bernstein
