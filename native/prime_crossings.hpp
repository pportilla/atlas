#pragma once
#include "prime_rees.hpp"
#include <functional>

namespace atlas::prime {
// On D(open), the total transform generates (strict * product(e_i^m_i))
// and the reduced exceptional locus is the union of V(e_i).
struct CrossingPatch {
    Poly open, strict;
    Basis exceptional;
    std::vector<mpz_class> orders;
};
// Rank tests for a known pure, reduced affine scheme of the supplied codimension.
Basis jacobian_minors(const AffineRing &, const Basis &, size_t rank);
using AvoidLocus = std::function<bool(const Basis &)>;
bool smooth_stratum(const AffineRing &, const Basis &, size_t codimension, const AvoidLocus &avoid = {});
bool transverse(const AffineRing &, Basis equations, const Basis &boundary, size_t codimension,
                const AvoidLocus &avoid = {});
bool smooth_model(const ReesChart &);
std::optional<CrossingPatch> propose_crossings(const ReesChart &, bool divide_in_chart = false);
std::optional<JsonValue> verify_patch(const ReesChart &, const CrossingPatch &, const Names &source,
                                      bool intrinsic);
} // namespace atlas::prime
