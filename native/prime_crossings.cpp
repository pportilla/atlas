// Local verification of strict normal crossings. All loci are scheme loci
// over F_p. Unit ideal tests detect points over every residue field.
#include "prime_crossings.hpp"
#include <algorithm>
#include <functional>
#include <map>

namespace atlas::prime {
namespace {
// Coefficients of exterior products of polynomial differentials are the
// Jacobian minors. These are polynomials, including on nonrational strata.
using Columns = std::vector<size_t>;
using Form = std::map<Columns, Poly>;
Form wedge(const AffineRing &r, const Form &previous, const Basis &row) {
    Form next;
    for (const auto &[columns, coefficient] : previous)
        for (size_t j = 0; j < row.size(); ++j) {
            auto at = std::lower_bound(columns.begin(), columns.end(), j);
            if ((at != columns.end() && *at == j) || row[j].empty())
                continue;
            Columns indices(columns.begin(), at);
            indices.push_back(j);
            indices.insert(indices.end(), at, columns.end());
            auto term = r.multiply(coefficient, row[j]);
            if ((columns.end() - at) % 2 == 0)
                term = r.difference({}, term);
            next[indices] = r.difference(std::move(next[indices]), term);
        }
    return next;
}
// Visit products of rows in the exterior algebra until the callback accepts a minor.
bool visit_minors(const AffineRing &r, const Basis &eq, size_t rank,
                  const std::function<bool(const Poly &)> &visit) {
    if (rank == 0)
        return visit(r.one());
    if (rank > r.names.size() || rank > eq.size())
        return false;
    std::vector<Basis> rows;
    for (const auto &f : eq) {
        Basis row;
        for (size_t i = 0; i < r.names.size(); ++i)
            row.push_back(r.derivative(f, i));
        rows.push_back(std::move(row));
    }
    std::function<bool(size_t, size_t, const Form &)> minors = [&](size_t start, size_t needed,
                                                                   const Form &form) {
        if (needed == 0) {
            for (const auto &[columns, minor] : form)
                if (!minor.empty() && visit(minor))
                    return true;
            return false;
        }
        for (size_t i = start; i + needed <= rows.size(); ++i) {
            auto next = wedge(r, form, rows[i]);
            if (!next.empty() && minors(i + 1, needed - 1, next))
                return true;
        }
        return false;
    };
    return minors(0, rank, {{{}, r.one()}});
}
} // namespace
Basis jacobian_minors(const AffineRing &r, const Basis &eq, size_t rank) {
    Basis result;
    visit_minors(r, eq, rank, [&](const Poly &minor) {
        if (minor.size() == 1 && minor.begin()->first == Powers(r.names.size())) {
            result = {r.one()};
            return true;
        }
        result.push_back(minor);
        return false;
    });
    return result;
}
bool smooth_stratum(const AffineRing &r, const Basis &eq, size_t rank, const AvoidLocus &avoid) {
    if (rank == 0)
        return true;
    Basis bad = eq;
    return visit_minors(r, eq, rank,
                        [&](const Poly &minor) {
                            if (minor.size() == 1 && minor.begin()->first == Powers(r.names.size()))
                                return true;
                            bad.push_back(minor);
                            return false;
                        }) ||
           r.empty(bad) || (avoid && avoid(bad));
}
bool transverse(const AffineRing &r, Basis eq, const Basis &boundary, size_t codimension,
                const AvoidLocus &avoid) {
    std::function<bool(size_t, size_t)> visit = [&](size_t start, size_t rank) {
        if (!smooth_stratum(r, eq, rank, avoid))
            return false;
        for (size_t j = start; j < boundary.size(); ++j) {
            eq.push_back(boundary[j]);
            if (!visit(j + 1, rank + 1))
                return false;
            eq.pop_back();
        }
        return true;
    };
    return visit(0, codimension);
}
namespace {
bool associates(const AffineRing &r, const Basis &relations, const Poly &a, const Poly &b) {
    if (a == b)
        return true;
    if (relations.empty()) {
        if (a.size() != b.size() || a.empty())
            return false;
        // Units in a polynomial ring over a field are the nonzero constants.
        const auto scale = r.divide(a.begin()->second, b.begin()->second);
        return std::equal(a.begin(), a.end(), b.begin(), [&](const auto &x, const auto &y) {
            return x.first == y.first && x.second == r.product(scale, y.second);
        });
    }
    auto eq = relations;
    eq.push_back(b);
    if (!r.remainder(a, r.basis(eq)).empty())
        return false;
    eq.back() = a;
    return r.remainder(b, r.basis(eq)).empty();
}
} // namespace
std::optional<CrossingPatch> propose_crossings(const ReesChart &chart, bool divide_in_chart) {
    const auto &r = chart.ring;
    CrossingPatch p{r.one(), r.one(), {}, {}};
    auto factors = r.factors(divide_in_chart ? chart.pivot : chart.total);
    if (!factors)
        return {};
    if (divide_in_chart) {
        p.strict = chart.total;
        for (const auto &[g, ignored] : *factors) {
            auto eq = chart.relations;
            eq.push_back(g);
            if (r.empty(eq))
                continue;
            // Divide by powers 1,2,4,..., then recover the residual order in
            // descending order. This also handles multiplicities wider than a word.
            Basis powers;
            auto power = g;
            mpz_class m = 0, step = 1;
            while (auto quotient = r.quotient(chart.relations, p.strict, power)) {
                p.strict = *quotient;
                m += step;
                powers.push_back(power);
                power = r.remainder(r.multiply(power, power), chart.relations);
                step *= 2;
            }
            for (auto it = powers.rbegin(); it != powers.rend(); ++it) {
                step /= 2;
                if (auto quotient = r.quotient(chart.relations, p.strict, *it)) {
                    m += step;
                    p.strict = *quotient;
                }
            }
            if (m == 0)
                return {};
            p.exceptional.push_back(g);
            p.orders.push_back(m);
        }
        return p;
    }
    // A normal form can factor as a polynomial before passing to the
    // quotient. This is only a proposal; verify_patch checks both ideals.
    for (const auto &[g, m] : *factors) {
        auto eq = chart.relations;
        eq.push_back(g);
        if (r.radical_contains(eq, chart.pivot)) {
            p.exceptional.push_back(g);
            p.orders.push_back(m);
        } else
            p.strict = r.multiply(p.strict, g);
    }
    return p;
}

bool smooth_model(const ReesChart &chart) {
    const auto &r = chart.ring;
    const auto c = r.names.size() - chart.dimension;
    if (!smooth_stratum(r, chart.relations, c))
        return false;
    auto eq = chart.relations;
    eq.push_back(chart.total);
    const auto strict = r.saturate(eq, chart.pivot);
    return smooth_stratum(r, strict, c + 1);
}
std::optional<JsonValue> verify_patch(const ReesChart &chart, const CrossingPatch &patch, const Names &source,
                                      bool intrinsic) {
    if (patch.orders.size() != patch.exceptional.size() || patch.strict.empty() || patch.open.empty())
        return {};
    const bool localize = patch.open != chart.ring.one();
    auto r = localize ? chart.ring.extend("inv") : chart.ring;
    auto include = [&](const Poly &g) { return localize ? lift(g) : g; };
    Basis eq = localize ? lifted(chart.relations) : chart.relations;
    if (localize) {
        eq.push_back(r.difference(r.multiply(r.variable(0), lift(patch.open)), r.one()));
        eq = r.basis(eq);
        if (eq == Basis{r.one()})
            return {};
    }
    auto strict = include(patch.strict), pivot = include(chart.pivot), total = include(chart.total);
    Basis boundary;
    Poly exceptional = r.one(), product = strict;
    JsonValue local(Json::arrayValue);
    for (size_t i = 0; i < patch.orders.size(); ++i) {
        const auto &m = patch.orders[i];
        const auto g = include(patch.exceptional[i]);
        if (m <= 0 || g.empty())
            return {};
        boundary.push_back(g);
        exceptional = r.multiply(exceptional, g);
        auto power = m == 1 ? g : r.read("(" + r.text(g) + ")^" + m.get_str());
        product = r.remainder(r.multiply(product, power), eq);
        JsonValue local_factor;
        local_factor["equation"] = r.text(g);
        local_factor["total_multiplicity"] = integer_json(m);
        local.append(local_factor);
    }
    if (!associates(r, eq, total, product))
        return {};
    if (pivot != exceptional) {
        auto test = eq;
        test.push_back(pivot);
        if (!r.radical_contains(test, exceptional))
            return {};
        test.back() = exceptional;
        if (!r.radical_contains(test, pivot))
            return {};
    }
    if (strict != r.one())
        boundary.push_back(strict);
    if (!transverse(r, eq, boundary, r.names.size() - chart.dimension))
        return {};
    JsonValue result;
    result["coordinates"] = JsonValue(Json::arrayValue);
    for (const auto &name : r.names)
        result["coordinates"].append(name);
    result["strict_transform"] = r.text(strict);
    result["ambient_total_transform"] = r.text(total);
    result["local_exceptional"] = local;
    result["exceptional"] = JsonValue(Json::arrayValue);
    result["pivot_generator"] = r.text(pivot);
    for (size_t j = 0; j < source.size(); ++j)
        result["map"][source[j]] = r.text(include(chart.projection[j]));
    if (intrinsic) {
        eq.push_back(strict);
        eq = r.basis(eq);
    }
    result["ambient_ideal"] = texts(r, eq);
    return result;
}
} // namespace atlas::prime
