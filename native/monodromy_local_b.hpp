#pragma once

#include "rational_sparse_json.hpp"

namespace atlas::monodromy {

// Exact polynomial at a rational point, or orders at the requested roots.
Json::Value bernstein_sato(const sparse_json::Terms& terms, std::size_t width,
                           const Json::Value& roots, const Json::Value& point);

// The scalar polynomial after adjoining an ideal to the equation f.
Json::Value bernstein_quotient(const sparse_json::Terms& terms, std::size_t width,
                               const Json::Value& ideal, const Json::Value& roots, const Json::Value& point);

// Minimal polynomial on the quotient by the generators vanishing at a point.
Json::Value bernstein_point_quotient(const sparse_json::Terms& terms, std::size_t width,
                                     const Json::Value& point);

// Decide membership in the nearby Milnor eigenvalue set for rational
// pole values. Each input string keys a root (or null) and the tested shifts.
Json::Value local_eigenvalues(const sparse_json::Terms& terms, std::size_t width,
                              const Json::Value& values);

}  // namespace atlas::monodromy
