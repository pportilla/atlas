// Local Bernstein–Sato polynomials and nearby monodromy witnesses.
#include "monodromy_local_b.hpp"
#include "monodromy_weyl.hpp"
#include "local_monomial.hpp"
#include "primary_decomposition.hpp"
#include <algorithm>
#include <optional>
#include <set>

namespace atlas::monodromy {
namespace {
using namespace sparse_json;
using monodromy_weyl::Annihilator;

// A coordinate monomial times a local unit has the local b-function
// product over all i and 1 <= j <= a_i of (s + j/a_i). A smooth
// equation is the same calculation with one exponent equal to 1.
std::optional<Powers> coordinate_model(const Terms& f, const Row& point) {
    Powers powers = f.begin()->first;
    for (const auto& [e, c] : f)
        for (size_t j = 0; j < e.size(); ++j) powers[j] = std::min(powers[j], e[j]);
    Terms residual;
    for (const auto& [e, c] : f) {
        auto m = e;
        for (size_t j = 0; j < e.size(); ++j) m[j] -= powers[j];
        residual.emplace(std::move(m), c);
    }
    if (monodromy_weyl::is_unit(residual, point)) {
        for (size_t j = 0; j < point.size(); ++j)
            if (point[j]) powers[j] = 0;
        return powers;
    }
    if (std::all_of(point.begin(), point.end(), [](const Q& q) { return !q; }))
        for (const auto& [e, c] : f)
            if (local::total_degree(e) == 1) return Powers{1};
    return std::nullopt;
}

Z monomial_multiplicity(const Powers& powers, const Q& alpha) {
    if (alpha < -1 || alpha >= 0) return 0;
    Z result = 0;
    for (const Z& e : powers)
        if (e > 0 && mpz_divisible_p(e.get_mpz_t(), alpha.get_den_mpz_t())) ++result;
    return result;
}

using PlanePowers = std::set<std::pair<Z, Z>>;

// Write f = F + w^a U for each coordinate w, with F independent of w.
// If g^b exactly divides F and g does not divide U|_{w=0}, then on a
// dense open of w=g=0 the two units can be absorbed into w and g.
// The local b-function there divides the one at the origin when g(0)=0.
PlanePowers transverse_plane_powers(const Terms& f, size_t width) {
    PlanePowers models;
    if (width < 2 || width > 8 || f.size() > 256) return models;
    for (size_t w = 0; w < width; ++w) {
        Z a = 0;
        for (const auto& [e, c] : f)
            if (e[w] > 0 && (a == 0 || e[w] < a)) a = e[w];
        if (a < 2) continue;
        Terms slice, leading;
        for (const auto& [e, c] : f) {
            if (e[w] == 0) slice.emplace(e, c);
            if (e[w] == a) {
                Powers base = e;
                base[w] = 0;
                leading.emplace(std::move(base), c);
            }
        }
        if (slice.empty()) continue;
        try {
            primary::CertificateBudget budget(16000);
            for (const auto& [g, b] : primary::factors(slice, width)) {
                if (b >= 2 && !g.count(Powers(width)) && !primary::member_lex(leading, {g}))
                    models.emplace(a, b);
            }
        } catch (const std::runtime_error&) {
            // A declined factorization leaves the Weyl test available.
        }
    }
    return models;
}

bool transverse_plane_root(const PlanePowers& models, const Q& alpha) {
    // The reduced b-roots of u^a+v^b are -(i/a+j/b), 0<i<a, 0<j<b.
    for (const auto& [a, b] : models) {
        const Q scaled = -alpha * b;
        for (Z j = 1; j < b; ++j) {
            const Q i = (scaled - j) * a / b;
            if (i.get_den() == 1 && i > 0 && i < a) return true;
        }
    }
    return false;
}

using Roots = std::map<Q, Z>;

Terms nonzero_input(const Terms& terms, size_t width) {
    Terms f;
    for (const auto& [powers, c] : terms) {
        if (powers.size() != width) throw std::invalid_argument("Invalid polynomial dimension.");
        if (c != 0) f.emplace(powers, c);
    }
    if (f.empty()) throw std::invalid_argument("A Bernstein–Sato polynomial requires a nonzero polynomial.");
    return f;
}

Roots reduced_roots(const Annihilator& ann, bool homogeneous, const Row& point) {
    // At a homogeneous input every local equation at 0 holds on a
    // neighbourhood meeting every scaling orbit. Otherwise a global
    // root need not occur at 0, even with its multiplicity reduced.
    Roots result;
    for (const auto& [factor, power] : primary::factors(ann.global_reduced_polynomial(), 1)) {
        if (factor.empty() || factor.rbegin()->first != Powers{1})
            throw std::logic_error("Expected rational linear Bernstein factors.");
        auto it = factor.find(Powers{0});
        const Q root = it == factor.end() ? Q(0) : Q(-it->second / factor.rbegin()->second);
        const Z local = homogeneous ? power : ann.local_reduced_multiplicity(root, point, power);
        if (local) result[root] = local;
    }
    return result;
}
}  // namespace

Json::Value bernstein_sato(const Terms& terms, size_t width, const Json::Value& roots,
                           const Json::Value& coordinates) {
    const auto point = coordinates.isNull() ? Row(width) : read_row(coordinates);
    if (point.size() != width) throw std::invalid_argument("Invalid Bernstein point dimension.");
    const Terms f = nonzero_input(terms, width);
    const bool complete = roots.isNull();
    if (!complete && !roots.isArray())
        throw std::invalid_argument("Expected a list of rational root values.");
    Roots orders;
    for (const auto& item : roots) {
        Q x(item.asString(), 10);
        if (!x.get_den()) throw std::invalid_argument("Zero denominator in Bernstein root.");
        x.canonicalize();
        orders.emplace(x, 0);
    }
    Json::Value out(Json::objectValue);
    out["complete"] = complete;
    out["progressions"] = Json::arrayValue;
    Z degree = 0;
    if (const auto powers = coordinate_model(f, point)) {
        out["method"] = "coordinate";
        if (complete) {
            for (const Z& e : *powers) degree += e;
            if (degree > 10000) {
                // A finite product description keeps the result exact at
                // arbitrarily wide exponents without allocating one row per root.
                for (const Z& e : *powers)
                    if (e > 0) out["progressions"].append(e.get_str());
            } else {
                for (const Z& e : *powers)
                    for (Z i = 1; i <= e; ++i) ++orders[-Q(i) / e];
            }
        } else {
            for (auto& [root, power] : orders) power = monomial_multiplicity(*powers, root);
        }
    } else {
        out["method"] = "weyl";
        std::optional<Annihilator> ann;
        if (complete) {
            const auto degree0 = local::total_degree(f.begin()->first);
            const bool homogeneous = std::all_of(point.begin(), point.end(), [](const Q& q) { return !q; })
                && std::all_of(f.begin(), f.end(), [&](const auto& term) {
                    return local::total_degree(term.first) == degree0;
                });
            ann.emplace(f, width);
            orders = reduced_roots(*ann, homogeneous, point);
            ++orders[-1];
            for (const auto& [root, power] : orders) degree += power;
        } else {
            for (auto& [root, power] : orders) {
                if (root >= 0 || root < -Z(width)) continue;
                if (!ann) ann.emplace(f, width);
                power = ann->local_reduced_multiplicity(root, point);
                if (root == -1) ++power;
            }
        }
    }
    if (complete) out["degree"] = degree.get_str();
    out["roots"] = Json::arrayValue;
    out["multiplicities"] = Json::objectValue;
    for (const auto& [root, power] : orders) {
        if (power) out["roots"].append(root.get_str());
        out["multiplicities"][root.get_str()] = power.get_str();
    }
    return out;
}

Json::Value local_eigenvalues(const sparse_json::Terms& terms, std::size_t width,
                              const Json::Value& values) {
    using namespace sparse_json;
    if (!values.isArray()) throw std::invalid_argument("Expected an array of rational poles.");
    const Terms f = nonzero_input(terms, width);
    const auto model = coordinate_model(f, Row(width));
    const auto transverse = model ? PlanePowers{} : transverse_plane_powers(f, width);
    std::optional<Annihilator> annihilator;
    std::map<Q, Json::Value> by_residue;
    Json::Value result(Json::objectValue);
    for (const auto& value : values) {
        const std::string key = value.asString();
        Q slope(key, 10);
        if (slope.get_den() == 0) throw std::invalid_argument("Zero denominator in monodromy pole.");
        slope.canonicalize();
        Z remainder;
        mpz_fdiv_r(remainder.get_mpz_t(), slope.get_num_mpz_t(), slope.get_den_mpz_t());
        const Q residue(remainder, slope.get_den());
        auto [found, inserted] = by_residue.try_emplace(residue);
        if (inserted) {
            auto& decision = found->second;
            decision["root"] = Json::nullValue;
            decision["tested_roots"] = Json::arrayValue;
            // Saito, On microlocal b-function, Prop. 0.3 and Thm. 0.4:
            // all local roots lie in [-width,0), including the ordinary -1.
            // Malgrange--Kashiwara identifies their exponentials with the
            // union of Milnor cohomology eigenvalues in the germ.
            Q alpha = residue - 1;
            for (std::size_t shift = 0; shift < width; ++shift, --alpha) {
                decision["tested_roots"].append(alpha.get_str());
                bool present = model ? monomial_multiplicity(*model, alpha) != 0 : transverse_plane_root(transverse, alpha);
                if (!model && !present) {
                    if (!annihilator) annihilator.emplace(f, width);
                    present = annihilator->local_root(alpha);
                }
                if (present) {
                    decision["root"] = alpha.get_str();
                    break;
                }
            }
        }
        result[key] = found->second;
    }
    return result;
}

}  // namespace atlas::monodromy
