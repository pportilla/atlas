#include "prime_localization.hpp"
#include "affine_ideal_resolution.hpp"
#include "prime_witness_enumeration.hpp"
#include "local_dimension.hpp"
#include "localization.hpp"
#include <algorithm>
#include <numeric>

namespace atlas::prime {
size_t ideal_height(const AffineRing &r, const Basis &gb) {
    std::vector<std::vector<int>> supports;
    for (const auto &g : gb) {
        const auto &leading = g.rbegin()->first;
        std::vector<int> support;
        for (size_t j = 0; j < leading.size(); ++j)
            if (leading[j] != 0)
                support.push_back(j);
        supports.push_back(std::move(support));
    }
    return r.names.size() - local::monomial_support_dimension(std::move(supports), r.names.size());
}
namespace {
Poly drop(const Poly &f, size_t n) {
    Poly result;
    for (const auto &[e, c] : f)
        result.emplace(Powers(e.begin() + n, e.end()), c);
    return result;
}
Poly swap_axis(const Poly &f, size_t axis) {
    Poly out;
    for (const auto &[e, c] : f) {
        auto v = e;
        std::swap(v[0], v[axis]);
        out.emplace(std::move(v), c);
    }
    return out;
}

// Eliminate a coordinate rationally: h*y+b=0 identifies the quotient
// after inverting h with the localized elimination algebra. Saturation
// checks injection before passing to the smaller presentation.
std::optional<bool> birational_prime(const AffineRing &r, const Basis &gb) {
    if (gb.empty())
        return true;
    if (gb == Basis{r.one()})
        return false;
    if (gb.size() == 1) {
        const auto factors = r.factors(gb.front());
        if (!factors)
            throw std::runtime_error("Finite-field factorization failed during primality checking.");
        return factors->size() == 1 && factors->front().second == 1;
    }
    for (size_t axis = 0; axis < r.names.size(); ++axis) {
        Basis ordered = gb;
        auto work = r;
        if (axis) {
            std::swap(work.names[0], work.names[axis]);
            for (auto &row : ordered)
                row = swap_axis(row, axis);
            ordered = work.basis(ordered);
        }
        for (const auto &g : ordered) {
            if (g.rbegin()->first.front() != 1)
                continue;
            Poly h;
            for (const auto &[e, c] : g)
                if (e[0] == 1) {
                    auto k = e;
                    k[0] = 0;
                    h.emplace(std::move(k), c);
                }
            // h is reduced modulo the elimination basis and nonzero.
            if (h != work.one() && work.saturate(ordered, h) != ordered)
                return false;
            Basis eliminated;
            for (const auto &row : ordered)
                if (row.rbegin()->first[0] == 0)
                    eliminated.push_back(drop(row, 1));
            auto smaller = work;
            smaller.names.erase(smaller.names.begin());
            if (auto decision = birational_prime(smaller, eliminated))
                return decision;
            break;
        }
    }
    return {};
}
bool finite_prime(const AffineRing &r, const Basis &gb) {
    if (r.extension) {
        // K[x]/P is the same ring as F_p[x,a]/(m(a), lifted P).
        // Factor only over F_p here. Crossing-factor proposals over very
        // large extensions need not be irreducibility certificates.
        AffineRing expanded{r.field, r.names};
        expanded.names.push_back(r.extension->name);
        Basis rows;
        for (const auto &g : gb)
            rows.push_back(r.extension->expand(g));
        Poly m;
        Powers e(expanded.names.size());
        for (const auto &c : r.extension->modulus) {
            if (c != 0)
                m[e] = c;
            ++e.back();
        }
        rows.push_back(m);
        return finite_prime(expanded, expanded.basis(rows));
    }
    if (auto answer = birational_prime(r, gb))
        return *answer;
    // A factorization of a defining equation often gives zero divisors
    // immediately, including for nonreduced zero-dimensional quotients.
    for (const auto &g : gb)
        if (auto fs = r.factors(g)) {
            for (const auto &[a, m] : *fs) {
                if (r.remainder(a, gb).empty())
                    continue;
                auto b = r.quotient({}, g, a);
                if (b && !r.remainder(*b, gb).empty())
                    return false;
            }
        }
    // A finitely generated field over a perfect field has a separating
    // transcendence basis among its generators and a primitive element
    // over that rational function field. Clearing a common denominator
    // in the independent variables makes a polynomial primitive element.
    // In a non-domain, a pair of nonzero residue classes has zero product.
    auto graph = r.extend("primitive");
    auto lifted_rows = lifted(gb);
    auto primitive = [&](const Poly &t) {
        auto rows = lifted_rows;
        rows.push_back(graph.difference(graph.variable(0), lift(t)));
        return birational_prime(graph, graph.basis(rows));
    };
    Poly sum;
    for (size_t j = 0; j < r.names.size(); ++j)
        r.accumulate(sum, r.variable(j).begin()->first, 1);
    if (auto answer = primitive(sum))
        return *answer;
    for (mpz_class i = 0;; ++i) {
        const auto indices = natural_list(i);
        if (indices.size() == 2) {
            auto a = r.remainder(polynomial_number(r, indices[0]), gb);
            auto b = r.remainder(polynomial_number(r, indices[1]), gb);
            if (!a.empty() && !b.empty() && r.remainder(r.multiply(a, b), gb).empty())
                return false;
        }
        if (auto answer = primitive(polynomial_number(r, i)))
            return *answer;
    }
}
} // namespace
PrimeLocalization::PrimeLocalization(const AffineRing &r, const Basis &generators)
    : source(r), prime(r.basis(generators)) {
    // Distinct coordinate leading terms in a reduced basis express those
    // coordinates polynomially in the free coordinates over the given field.
    if (std::all_of(prime.begin(), prime.end(), [](const Poly &g) {
            const auto &e = g.rbegin()->first;
            return std::count(e.begin(), e.end(), 0) + 1 == static_cast<long>(e.size()) &&
                   std::find(e.begin(), e.end(), 1) != e.end();
        })) {
        at_origin = prime.size() == r.names.size() &&
                    std::all_of(prime.begin(), prime.end(), [](const Poly &g) { return g.size() == 1; });
        return;
    }
    if (!r.field)
        localization::validate_prime_basis(prime, r.names.size());
    else if (!finite_prime(r, prime))
        throw std::invalid_argument("Localization requires a proper prime ideal.");
}
bool PrimeLocalization::unit(const Poly &f) const {
    if (f.empty())
        return false;
    if (at_origin) {
        // The residue at (x_1,...,x_n) is the lexicographically first term
        // exactly when that term is constant. No polynomial division is needed.
        const auto &powers = f.begin()->first;
        return std::all_of(powers.begin(), powers.end(), [](const auto &e) { return e == 0; });
    }
    return !source.remainder(f, prime).empty();
}
JsonValue PrimeLocalization::ideal_presentation(const Basis &equations, const JsonValue &presentation) const {
    if (!presentation.isObject() || !presentation["denominators"].isArray())
        throw std::invalid_argument("A local ideal requires ordered generator denominators.");
    JsonValue checked;
    size_t relations = 0;
    if (presentation.isMember("relation_count")) {
        const auto &count = presentation["relation_count"];
        const auto &order = presentation["quotient_order"];
        if (!count.isUInt() || (order != "lex" && order != "grevlex"))
            throw std::invalid_argument("Invalid quotient presentation of the local ideal.");
        relations = count.asUInt();
        checked["relation_count"] = count;
        checked["quotient_order"] = order;
    }
    const auto &denominators = presentation["denominators"];
    if (relations > equations.size() || denominators.size() != equations.size() - relations)
        throw std::invalid_argument("Each local generator requires a numerator and a denominator.");
    // The ambient equations already lie in P. Inverting each s outside P
    // identifies (B, n_1, ..., n_k)R_P/B with (n_1/s_1, ..., n_k/s_k).
    auto ds = read_basis(source, denominators);
    for (const auto &s : ds)
        if (!unit(s))
            throw std::invalid_argument("A local ideal generator denominator belongs to the specified prime.");
    checked["denominators"] = texts(source, ds);
    if (checked.size() != presentation.size())
        throw std::invalid_argument("Unknown field in the local ideal presentation.");
    return checked;
}
std::optional<Poly> PrimeLocalization::avoiding(const AffineRing &chart, const Basis &images,
                                                const Basis &bad) const {
    auto gb = chart.basis(bad);
    if (gb == Basis{chart.one()})
        return source.one();
    if (gb.empty())
        return {};
    if (chart.names == source.names) {
        std::vector<bool> fixed;
        for (size_t j = 0; j < images.size(); ++j)
            fixed.push_back(images[j] == source.variable(j));
        for (const auto &g : gb) {
            bool from_source = true;
            for (const auto &[e, c] : g)
                for (size_t j = 0; j < e.size(); ++j)
                    if (e[j] != 0 && !fixed[j])
                        from_source = false;
            if (from_source && unit(g))
                return g;
        }
        if (std::all_of(fixed.begin(), fixed.end(), [](bool f) { return f; }))
            return {};
    }
    // Eliminate chart coordinates from J+(x_j-projection_j). The first
    // block uses internal coordinate positions only (no parsing by name).
    const auto width = chart.names.size(), n = source.names.size();
    auto graph = chart;
    graph.names.resize(width + n);
    auto embed = [&](const Poly &f) {
        Poly out;
        for (const auto &[e, c] : f) {
            auto v = e;
            v.resize(width + n);
            out.emplace(std::move(v), c);
        }
        return out;
    };
    Basis rows;
    for (const auto &f : gb)
        rows.push_back(embed(f));
    for (size_t j = 0; j < n; ++j)
        rows.push_back(graph.difference(graph.variable(width + j), embed(images[j])));
    for (const auto &f : graph.basis(rows)) {
        const auto &head = f.rbegin()->first;
        if (std::all_of(head.begin(), head.begin() + width, [](const auto &e) { return e == 0; })) {
            auto g = drop(f, width);
            if (unit(g))
                return g;
        }
    }
    return {};
}

namespace {
// Arithmetic repeatedly uses the same base. Retain one fully validated
// presentation per thread, keyed by all ring data. Replay constructs its own.
struct FractionContext {
    JsonValue key;
    std::unique_ptr<Field> p;
    AffineRing ring;
    PrimeLocalization local;
    Basis relations;
    FractionContext(const JsonValue &q)
        : key(q), p(q["coefficient_field"]["kind"] == "rational"
                        ? nullptr
                        : std::make_unique<Field>(q["coefficient_field"]["characteristic"].asString())),
          ring{p.get(), resolution_variables(q["variables"], true),
               p ? read_extension(q["coefficient_field"], *p) : nullptr},
          local(ring, read_basis(ring, q["prime"])), relations(ring.basis(read_basis(ring, q["relations"]))) {
        for (const auto &g : relations)
            if (local.unit(g))
                throw std::invalid_argument("The prime must contain the defining relations.");
        // For a monomial ideal, remove variable factors which are units.
        // Every associated prime of the resulting monomial ideal is
        // generated by remaining variables in P, so it is already contracted.
        if (!relations.empty() &&
            std::all_of(relations.begin(), relations.end(), [](const Poly &g) { return g.size() == 1; })) {
            for (size_t j = 0; j < ring.names.size(); ++j)
                if (local.unit(ring.variable(j))) {
                    for (auto &row : relations) {
                        auto e = row.begin()->first;
                        e[j] = 0;
                        row = {{std::move(e), 1}};
                    }
                }
            relations = ring.basis(relations);
        }
    }
};
} // namespace
JsonValue localization_operation(const JsonValue &q) {
    JsonValue key;
    for (auto name : {"coefficient_field", "variables", "prime", "relations"})
        key[name] = q[name];
    thread_local std::unique_ptr<FractionContext> last;
    if (!last || key != last->key)
        last = std::make_unique<FractionContext>(key);
    const auto &r = last->ring;
    const auto &local = last->local;
    const auto &relations = last->relations;
    JsonValue out;
    if (!q.isMember("action"))
        out["prime_basis"] = texts(r, local.prime);
    if (!q.isMember("action"))
        return out;
    auto read_fraction = [&](const JsonValue &value) {
        if (!value.isArray() || value.size() != 2 || !value[0].isString() || !value[1].isString())
            throw std::invalid_argument("Expected a numerator and denominator.");
        auto n = r.read(value[0].asString()), d = r.read(value[1].asString());
        if (!local.unit(d))
            throw std::invalid_argument("A localization denominator belongs to the specified prime.");
        return std::make_pair(std::move(n), std::move(d));
    };
    auto zero = [&](const Poly &f) {
        if (r.remainder(f, relations).empty())
            return true;
        if (relations.empty() || local.unit(f))
            return false;
        // f/1 vanishes iff (relations:f) meets the multiplicative set.
        for (const auto &multiple : r.intersect(relations, {f})) {
            auto h = r.quotient({}, multiple, f);
            if (!h)
                throw std::logic_error("Invalid principal-ideal intersection.");
            if (local.unit(*h))
                return true;
        }
        return false;
    };
    auto [n, d] = read_fraction(q["left"]);
    auto action = q["action"].asString();
    if (action == "power") {
        mpz_class exponent(q["exponent"].asString(), 10);
        if (exponent < 0) {
            if (!local.unit(n))
                throw std::invalid_argument("A negative power requires a unit in the local ring.");
            std::swap(n, d);
            exponent = -exponent;
        }
        auto power = [&](Poly base, mpz_class e) {
            auto result = r.one();
            while (e > 0) {
                if (mpz_odd_p(e.get_mpz_t()))
                    result = r.remainder(r.multiply(result, base), relations);
                e /= 2;
                if (e > 0)
                    base = r.remainder(r.multiply(base, base), relations);
            }
            return result;
        };
        n = power(n, exponent);
        d = power(d, exponent);
    } else if (action != "fraction") {
        auto [b, t] = read_fraction(q["right"]);
        if (action == "equal")
            return zero(r.difference(r.multiply(n, t), r.multiply(b, d)));
        if (action == "add" || action == "subtract") {
            auto term = r.multiply(b, d);
            if (action == "add")
                term = r.difference({}, term);
            n = r.difference(r.multiply(n, t), term);
            d = r.multiply(d, t);
        } else if (action == "multiply") {
            n = r.multiply(n, b);
            d = r.multiply(d, t);
        } else if (action == "divide") {
            if (!local.unit(b))
                throw std::invalid_argument("Division requires a unit in the local ring.");
            n = r.multiply(n, t);
            d = r.multiply(d, b);
        } else
            throw std::invalid_argument("Unknown local ring operation.");
    }
    out["unit"] = local.unit(n);
    out["zero"] = !out["unit"].asBool() && zero(n);
    if (out["zero"].asBool()) {
        n = {};
        d = r.one();
    }
    out["numerator"] = r.text(r.remainder(n, relations));
    out["denominator"] = r.text(r.remainder(d, relations));
    return out;
}
} // namespace atlas::prime
