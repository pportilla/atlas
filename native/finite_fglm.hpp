// Change a monic graded basis to reduced lex order in a finite-dimensional
// quotient. A missing pure power or an oversized staircase declines the route.
#pragma once
#include "finite_f4.hpp"
#include "prime_ideals.hpp"

namespace atlas::prime::finite_f4 {
std::optional<Basis> change_to_lex(const SmallFiniteField &k, size_t width,
                                   const std::vector<Row> &graded);
}
