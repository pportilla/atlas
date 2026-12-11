// Rebuild one standard affine of an ordinary blowup from its centre.
// Its algebra is the subalgebra A[g_j/g_i] of the source fraction field.
#pragma once
#include "prime_ideals.hpp"
#include <json/json.h>

namespace atlas::prime {
using JsonValue = Json::Value;
struct BlowupChart {
    AffineRing ring;
    Basis relations;  // Reduced lex basis for the ambient affine scheme.
    Basis projection; // Images of the source coordinates, in order.
    Poly pivot;
    size_t dimension;
};
struct ReesChart : BlowupChart {
    Poly total; // Total transform of a hypersurface equation.
};
BlowupChart blowup_chart(const AffineRing &, const Basis &centre, size_t pivot);
ReesChart rees_chart(const AffineRing &, const Poly &equation, const Basis &centre, size_t pivot);
Basis plane_newton_centre(const AffineRing &, const Poly &equation);

JsonValue texts(const AffineRing &, const Basis &);
} // namespace atlas::prime
