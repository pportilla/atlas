#pragma once
// Shared entry points of the central arrangement resolutions
// (native/plane_arrangement.cpp, native/hyperplane_arrangement.cpp).
#include "local_basis.hpp"
#include <json/json.h>
#include <utility>
#include <vector>

namespace atlas {

using ArrangementFactors = std::vector<std::pair<local::Polynomial, mpz_class>>;

// The distinct rational linear factors of a reduced homogeneous polynomial
// of degree between `minimum` and 12, or none. With `primitive_unit` the
// factors are primitive integral and the unit recovers the polynomial.
ArrangementFactors arrangement_hyperplanes(const local::Polynomial& f, size_t width, int minimum,
                                           mpq_class* primitive_unit = nullptr);

// The De Concini-Procesi model of a reduced essential central arrangement in
// four to eight variables (operation "wonderful" of atlas_plane_arrangement).
Json::Value wonderful_arrangement(const Json::Value& request);

}  // namespace atlas
