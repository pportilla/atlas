#pragma once

#include "groebner.hpp"

namespace atlas {

// Compute a reduced lex basis via a univariate representation when the last
// coordinate separates a finite reduced affine scheme.
bool shape_basis(const Ring& lex, const std::vector<Poly>& input, Engine& result);

// For a reconstructed homogeneous F4 basis only. The caller has established
// that the monic rows reduce to ideal elements at each CRT prime, that the
// heads survive at every prime, and that modulus is their product (the last
// witness prime can be omitted from that product). False asks for exact division.
bool norm_certificate(const Ring& h, const std::vector<Poly>& forms, const std::vector<Poly>& basis,
                      const std::vector<uint32_t>& primes, const Z& modulus);

} // namespace atlas
