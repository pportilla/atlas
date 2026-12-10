#pragma once

#include "membership_certificate.hpp"
#include <chrono>
#include <optional>

namespace atlas::certificate {
struct GaloisOrbit {
    std::vector<chart::Q> mu;  // monic irreducible polynomial for the free parameter
    std::vector<std::vector<chart::Q>> coordinates;  // in user axis order, ascending powers
};
struct FiniteLocus {
    bool certified = false;
    std::vector<GaloisOrbit> orbits;
};
// The search is tentative: once `budget` of wall-clock time has passed it
// declines with an uncertified answer, and the caller computes the locus in
// full. With no budget only the caller's own deadline applies.
inline constexpr std::chrono::milliseconds tentative_budget{12};
FiniteLocus finite_locus(const chart::Variables&, const chart::Ideal& equations,
                         const chart::Ideal& units, const CertificateCaps&,
                         std::optional<std::chrono::milliseconds> budget = tentative_budget);
}
