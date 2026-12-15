#pragma once
// Shared entry points of the central arrangement resolutions
// (native/plane_arrangement.cpp, native/hyperplane_arrangement.cpp).
#include "local_basis.hpp"
#include <json/json.h>
#include <utility>
#include <vector>

namespace atlas {

using ArrangementFactors = std::vector<std::pair<local::Polynomial, mpz_class>>;

// The distinct rational linear factors, optionally with repetitions in the
// input polynomial. A primitive unit requests integral primitive factors.
ArrangementFactors arrangement_hyperplanes(const local::Polynomial& f, size_t width, int minimum,
                                           mpq_class* primitive_unit = nullptr, bool weighted = false);

// The support determines every centre. Keep the order of its equations
// coupled to their weights through the chart and numerical computations.
struct ArrangementInput {
    std::vector<std::vector<mpq_class>> normals;
    std::vector<int> weights;
    mpq_class unit;
    int degree = 0;
    Json::Value divisor;

    void describe(Json::Value& proof) const;
};

ArrangementInput arrangement_input(const local::Polynomial& f, const std::vector<std::string>& names,
                                   bool weighted);

// The De Concini-Procesi model of an essential central arrangement in
// four to eight variables (operation "wonderful" of atlas_plane_arrangement).
Json::Value wonderful_arrangement(const Json::Value& request);

}  // namespace atlas
