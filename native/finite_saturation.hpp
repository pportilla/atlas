// Saturation of a zero-dimensional ideal through the Fitting decomposition of
// a multiplication map (native/ideal-algorithms.md, "Saturation of
// zero-dimensional ideals").
#ifndef ATLAS_FINITE_SATURATION_HPP
#define ATLAS_FINITE_SATURATION_HPP

#include "groebner.hpp"

#include <optional>
#include <vector>

namespace atlas {

// What the last call on this thread did, for tests and benchmarks.
struct FiniteSaturationReport {
    // 0 not attempted, 1 not zero-dimensional or too large, 2 u is a unit
    // modulo I, 3 reconstructed and certified, 4 gave up (the caller falls
    // back), 5 u is nilpotent modulo I.
    int outcome = 0;
    long dimension = 0, kernel = 0, index = 0, primes = 0, restarts = 0;
    // Wall time in all, in the images modulo primes, in lifting and in the
    // exact certificate.
    double seconds = 0, image_seconds = 0, lift_seconds = 0, certify_seconds = 0;
};
FiniteSaturationReport& finite_saturation_report();

// The reduced basis of I : u^infinity for the order of `basis`, a grevlex
// engine holding the reduced basis of I. `generators` generate I. The
// result is primitive with positive heads, largest head first, and is
// certified over Q. Nothing when R/I is infinite or has more than
// `max_dimension` standard monomials, or when a certificate cannot be
// completed; the caller then uses elimination.
std::optional<std::vector<Poly>> finite_saturation(Engine& basis, const std::vector<Poly>& generators, const Poly& u,
                                                   size_t max_dimension = 768);

}  // namespace atlas

#endif
