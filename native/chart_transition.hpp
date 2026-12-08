#pragma once
// Explicit coordinate changes between ordinary affine charts of a birational
// modification of affine space. See resolution-algorithms.md, "Common torus
// charts and incidence", on ordinary charts.
#include "local_basis.hpp"
#include "primary_decomposition.hpp"
#include <optional>

namespace atlas::transition {
using local::Basis;
using local::Polynomial;
// One reduced fraction (numerator, denominator) per target coordinate.
using Fractions = primary::FractionMap;

// The inverse of the polynomial map u -> (map_1(u), ..., map_n(u)) of affine
// n-space as reduced fractions in the base coordinates, the denominators
// lex-monic. The result is certified by the identity G(F(u)) = u of
// rational maps, with every composed denominator nonzero. It makes F
// generically injective, hence dominant and birational, and then also
// F(G(x)) = x. nullopt when the map is not birational or an exact
// computation exceeds its limits. Results are cached per thread.
std::optional<Fractions> inverse(const Basis &map, size_t width);
// Clear the cache of inverses of this thread (for benchmarks).
void forget();

// Whether the chart map restricts to an open immersion on the complement of
// the zero sets of the pivots: it is birational, with the certified inverse
// above, and its Jacobian determinant vanishes only where a pivot does. By
// Zariski's main theorem a birational étale map to affine space is an open
// immersion. This is the injectivity off the exceptional divisors that the
// closure of the self-overlap tests. Exceeded limits give false.
bool open_immersion(const Basis &map, size_t width, const Basis &pivots);

// The coordinates G(F(u)) of the composition of a polynomial map F in
// `width` variables with the fractions G on its target, each reduced to
// lowest terms with a lex-monic denominator. G may have any number of
// fractions, each in the map.size() target coordinates. nullopt when a
// composed denominator vanishes identically or FLINT declines the
// composition.
std::optional<Fractions> compose(const Fractions &inverse, const Basis &map, size_t width);
} // namespace atlas::transition
