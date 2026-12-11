// Effective enumeration over F_p. Every finite generator list and every
// principal-open normal-crossing witness has a finite index.
#pragma once
#include "prime_crossings.hpp"

namespace atlas::prime {
std::vector<mpz_class> natural_list(mpz_class index);
Poly polynomial_number(const AffineRing &, const mpz_class &index);
CrossingPatch patch_number(const AffineRing &, const mpz_class &index);
} // namespace atlas::prime
