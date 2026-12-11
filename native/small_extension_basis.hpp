// Direct monic reduced lex bases over a small, presented coefficient field.
// An empty optional lets the caller select the general prime-field or elimination route.
#pragma once
#include "prime_ideals.hpp"

namespace atlas::prime {
std::optional<Basis> small_extension_basis(const AffineRing &ring, const Basis &generators);
}
