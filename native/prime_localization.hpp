// The stalk of a polynomial ring A at P inverts exactly A minus P.
// A chart over A may discard V(J) on this base precisely when the
// contraction J ∩ A contains an element outside P.
#pragma once
#include "prime_rees.hpp"

namespace atlas::prime {
size_t ideal_height(const AffineRing &, const Basis &lex_basis);
struct PrimeLocalization {
    const AffineRing &source;
    Basis prime;
    PrimeLocalization(const AffineRing &, const Basis &generators);
    bool unit(const Poly &f) const;
    // Validate the presentation of J in (R/B)_P. The ordered ambient equations
    // are the generators of B followed by the numerators of generators of J.
    JsonValue ideal_presentation(const Basis &equations, const JsonValue &presentation) const;
    // Return a source denominator whose principal open misses the bad locus.
    std::optional<Poly> avoiding(const AffineRing &chart, const Basis &projection, const Basis &bad) const;
  private:
    bool at_origin = false;
};
JsonValue localization_operation(const JsonValue &);
} // namespace atlas::prime
