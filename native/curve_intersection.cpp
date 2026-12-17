#include "curve_intersection.hpp"
#include "local_point_quotient.hpp"
#include "primary_decomposition.hpp"
#include "quotient_ring.hpp"

namespace atlas::surface {
using namespace local;
namespace {
using Ring = quotient_ring::Ring;

// I : J = intersection_g ((I intersect (g))/g). On the smooth surface
// each step subtracts one copy of the Cartier divisor defined by J.
Basis subtract_curve(const Basis &ideal, const Basis &generators, size_t width) {
    std::optional<Basis> intersection;
    for (const auto &g : generators) {
        Basis part;
        for (const auto &f : primary::intersection_grevlex(ideal, {g}, width))
            part.push_back(primary::divides(f, g, width).value());
        if (!intersection)
            intersection = primary::reduced(part, width, false);
        else
            intersection = primary::intersection_grevlex(*intersection, part, width);
    }
    return intersection.value();
}

// Closure of the part away from V(J). For a finite scheme this retains
// each local ring with its full multiplicity, including at a tangency.
Basis outside(const Basis &ideal, const Basis &excluded, size_t width) {
    std::optional<Basis> result;
    for (const auto &g : excluded)
        if (!g.empty()) {
            auto part = primary::saturate_grevlex(ideal, g, width);
            if (!result)
                result = std::move(part);
            else
                result = primary::intersection_grevlex(*result, part, width);
        }
    if (!result)
        return {Polynomial{{Powers(width), 1}}};
    return std::move(*result);
}

std::optional<mpz_class> length(const Basis &basis, size_t width) {
    std::vector<Powers> heads;
    for (const auto &f : basis)
        if (!f.empty())
            heads.push_back(global_head(f, false));
    return monomial_point_quotient(width, heads, false).dimension;
}
} // namespace

std::optional<Intersection> intersect_pullback(size_t width, const Basis &surface, const Basis &curve,
                                               const Polynomial &function, const Basis &owned,
                                               const std::vector<Basis> &removed) {
    if (function.empty())
        return {};
    Ring carrier(surface, width, false), prime(curve, width, false);
    Basis generators;
    for (const auto &f : prime.basis()) {
        auto g = std::get<Polynomial>(carrier.evaluate("reduce", {f}));
        if (!g.empty())
            generators.push_back(std::move(g));
    }
    if (generators.empty())
        return {};
    // Factor before taking quotients. A monomial pullback can have very
    // large powers, whereas the orders and lengths are additive in factors.
    Intersection result{0, 0};
    for (const auto &[factor, power] : primary::factors(function, width)) {
        Basis residual = carrier.basis();
        residual.push_back(factor);
        residual = primary::reduced(residual, width, false);
        while (std::all_of(residual.begin(), residual.end(), [&](const auto &f) {
            return std::get<Polynomial>(prime.evaluate("reduce", {f})).empty();
        })) {
            auto next = subtract_curve(residual, generators, width);
            if (next == residual)
                return {}; // this coordinate vanishes on the whole sheet
            residual = std::move(next);
            result.order += power;
        }
        residual.insert(residual.end(), curve.begin(), curve.end());
        auto points = primary::reduced(residual, width, false);
        for (const auto &hole : removed)
            points = outside(points, hole, width);
        auto full = length(points, width);
        if (!full)
            return {};
        if (*full && !owned.empty()) {
            // Cutting by the ownership equations instead would truncate nilpotents.
            const auto rest = length(outside(points, owned, width), width);
            if (!rest)
                return {};
            *full -= *rest;
        }
        result.length += power * *full;
    }
    return result;
}
} // namespace atlas::surface
