#pragma once
#include <gmpxx.h>
#include <vector>

namespace atlas {
// Normalize a full-dimensional simplex of determinant one to volume one.
mpz_class lattice_volume(const std::vector<std::vector<mpz_class>>& points, size_t dimension);
} // namespace atlas
