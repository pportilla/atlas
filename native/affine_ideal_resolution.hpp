// Global resolution of an affine scheme over QQ or a finite field presented by an ideal.
// The certificate specifies an ordinary blowup in its polynomial ambient
// space. Each standard affine and saturated strict ideal is rebuilt on replay.
#pragma once
#include "prime_rees.hpp"

namespace atlas::prime {
Names resolution_variables(const JsonValue &, bool allow_empty = false);
Basis read_basis(const AffineRing &, const JsonValue &);
JsonValue resolve_ideal(const JsonValue &request);
JsonValue replay_ideal(const JsonValue &saved);
} // namespace atlas::prime
