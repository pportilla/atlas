// Monic reduced lex or grevlex bases over a small, presented coefficient field.
// An empty optional lets the caller select the general prime-field or elimination route.
#pragma once
#include "prime_ideals.hpp"

namespace atlas::prime {
std::optional<Basis> small_finite_basis(const AffineRing &ring, const Basis &generators, bool lex = true);
}
