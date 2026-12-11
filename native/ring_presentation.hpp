#pragma once
#include "prime_rees.hpp"

namespace atlas::prime {
JsonValue ring_presentation_operation(const JsonValue &request);
Poly ordered_remainder(const AffineRing &, Poly, const Basis &, bool lex);
Basis ordered_basis(const AffineRing &, const Basis &, bool lex, bool coefficient_axis=false);
Basis inhomogeneous_parts(const AffineRing &, const Basis &, const JsonValue &grading);
bool standard_generators(const AffineRing &, const Basis &, const Basis &relations, bool lex);
}
