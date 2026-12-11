#include "prime_localization.hpp"
#include "ring_presentation.hpp"
#include "affine_ideal_resolution.hpp"
#include "prime_witness_enumeration.hpp"
#include "local_dimension.hpp"
#include "localization.hpp"
#include "primary_decomposition.hpp"
#include <algorithm>
#include <numeric>
#include <set>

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
    std::vector<PrimeLocalization> primes;
    Basis relations;
    std::optional<Poly> inverted;
    bool total;
    std::optional<Basis> regular_factors;
    FractionContext(const JsonValue &q)
        : key(q), p(q["coefficient_field"]["kind"] == "rational"
                        ? nullptr : std::make_unique<Field>(q["coefficient_field"]["characteristic"].asString())),
          ring{p.get(), resolution_variables(q["variables"], true),
               p ? read_extension(q["coefficient_field"], *p) : nullptr},
          relations(ring.basis(read_basis(ring, q["relations"]))), total(q["kind"] == "total") {
        if (q["kind"] == "invert") {
            inverted = ring.read(q["element"].asString());
            relations = ring.saturate(relations,*inverted);
        } else if (!total) {
            if (q["primes"].isArray()) {
                for (const auto &rows : q["primes"])
                    primes.emplace_back(ring,read_basis(ring,rows));
            } else {
                primes.emplace_back(ring,read_basis(ring,q["prime"]));
            }
            if (primes.empty())
                throw std::invalid_argument("Supply at least one localization prime.");
            for (const auto &prime : primes)
                for (const auto &g : relations)
                    if (prime.unit(g))
                        throw std::invalid_argument("The prime must contain the defining relations.");
        }
        if (total && relations.size() == 1 && relations.front().size() == 1) {
            regular_factors.emplace();
            const auto &powers = relations.front().begin()->first;
            for (size_t j=0; j<powers.size(); ++j)
                if (powers[j] != 0) regular_factors->push_back(ring.variable(j));
        }
        if (q["quotient_relations"].isArray()) {
            auto extra = read_basis(ring,q["quotient_relations"]);
            std::vector<PrimeLocalization> surviving;
            if (total) {
                for (const auto &a : associated(relations))
                    primes.emplace_back(ring,a);
                total = false;
            }
            for (const auto &prime : primes)
                if (std::none_of(extra.begin(),extra.end(),[&](const Poly &g){return prime.unit(g);}))
                    surviving.push_back(prime);
            primes.swap(surviving);
            relations.insert(relations.end(),extra.begin(),extra.end());
            relations = !inverted && primes.empty() ? Basis{ring.one()} :
                        inverted ? ring.saturate(relations,*inverted) : ring.basis(relations);
        }
    }

    Basis colon(const Basis &ideal, const Poly &f) const {
        if (f.empty())
            return {ring.one()};
        Basis quotients;
        for (const auto &g : ring.intersect(ideal,{f})) {
            auto h = ring.quotient({},g,f);
            if (!h)
                throw std::logic_error("Invalid principal-ideal intersection.");
            quotients.push_back(std::move(*h));
        }
        return quotients;
    }

    bool unit(const Poly &f) const {
        if (f == ring.one())
            return true;
        if (inverted) {
            auto rows = relations;
            rows.push_back(f);
            return ring.radical_contains(rows,*inverted);
        }
        if (total) {
            if (relations.empty())
                return !f.empty();
            if (regular_factors)
                return std::all_of(regular_factors->begin(),regular_factors->end(),[&](const Poly &factor){
                    return !ring.remainder(f,{factor}).empty();
                });
            for (const auto &h : colon(relations,f))
                if (!ring.remainder(h,relations).empty())
                    return false;
            return true;
        }
        return std::all_of(primes.begin(),primes.end(),[&](const auto &p){return p.unit(f);});
    }

    // Recursing on I:a and I+(a) for a zero divisor produces a prime
    // filtration. Both ideals strictly increase, so Noetherianity terminates
    // the recursion. Its primes include every associated prime of R/I.
    void filtration(const Basis &gb, std::set<Basis> &seen, std::set<Basis> &out) const {
        if (gb == Basis{ring.one()} || !seen.insert(gb).second)
            return;
        if (finite_prime(ring,gb)) {
            out.insert(gb);
            return;
        }
        auto split = [&](const Poly &a) {
            if (ring.remainder(a,gb).empty()) return false;
            auto annihilator = ring.basis(colon(gb,a));
            if (annihilator == gb) return false;
            auto enlarged = gb;
            enlarged.push_back(a);
            filtration(annihilator,seen,out);
            filtration(ring.basis(enlarged),seen,out);
            return true;
        };
        for (const auto &g : gb)
            if (auto factors = ring.factors(g))
                for (const auto &[a,m] : *factors)
                    if (split(a)) return;
        // A nonprime ideal has a witness over the specified finite field.
        for (mpz_class i = 0;; ++i)
            if (split(polynomial_number(ring,i))) return;
    }

    std::set<Basis> associated(const Basis &ideal) const {
        std::set<Basis> result;
        if (!p) {
            for (const auto &c : primary::decompose(ideal,ring.names.size(),true))
                result.insert(c.prime);
            return result;
        }
        std::set<Basis> seen, candidates;
        filtration(ideal,seen,candidates);
        for (const auto &prime : candidates) {
            // P is associated iff a generator of (I:P)/I survives at P.
            Basis killed{ring.one()};
            for (const auto &g : prime)
                killed = ring.intersect(killed,colon(ideal,g));
            for (const auto &a : killed) {
                if (ring.remainder(a,ideal).empty()) continue;
                auto annihilator = colon(ideal,a);
                if (std::all_of(annihilator.begin(),annihilator.end(),[&](const Poly &h){
                        return ring.remainder(h,prime).empty();
                    })) {
                    result.insert(prime);
                    break;
                }
            }
        }
        return result;
    }

    Basis contract(const Basis &ideal) const {
        if (inverted)
            return ring.saturate(ideal,*inverted);
        auto rows = ring.basis(ideal);
        if (rows.empty() || rows == Basis{ring.one()} || (total && rows == relations))
            return rows;
        if (total && relations.empty())
            return {ring.one()};
        std::set<Basis> targets;
        if (total)
            targets = associated(relations);
        else
            for (const auto &prime : primes)
                targets.insert(prime.prime);
        std::set<Basis> seen, candidates;
        if (p) filtration(rows,seen,candidates);
        Basis result{ring.one()};
        for (const auto &target : targets) {
            if (!p) {
                result = ring.intersect(result,localization::contract(rows,target,ring.names.size()));
                continue;
            }
            // Kill exactly the primary components whose radicals do not
            // lie in P, by inverting one element of each such radical minus P.
            auto contracted = rows;
            for (const auto &candidate : candidates)
                for (const auto &g : candidate)
                    if (!ring.remainder(g,target).empty()) {
                        contracted = ring.saturate(contracted,g);
                        break;
                    }
            result = ring.intersect(result,contracted);
        }
        return result;
    }
    bool contains(const Basis &gb, const Poly &f) const {
        if (ring.remainder(f,gb).empty())
            return true;
        if (inverted)
            return ring.remainder(f,ring.saturate(gb,*inverted)).empty();
        if (total)
            return gb == relations ? false : ring.remainder(f,ring.basis(contract(gb))).empty();
        if (gb.empty())
            return false;
        auto quotients = f == ring.one() ? gb : colon(gb,f);
        // Finite prime avoidance: the colon meets S iff no listed prime contains it.
        return std::all_of(primes.begin(),primes.end(),[&](const auto &prime){
            return std::any_of(quotients.begin(),quotients.end(),[&](const Poly &g){return prime.unit(g);});
        });
    }
};
} // namespace
JsonValue localization_operation(const JsonValue &q) {
    JsonValue key;
    for (auto name : {"coefficient_field", "variables", "prime", "relations", "kind", "element", "primes", "quotient_relations"})
        key[name] = q[name];
    thread_local std::unique_ptr<FractionContext> last;
    if (!last || key != last->key)
        last = std::make_unique<FractionContext>(key);
    const auto &r = last->ring;
    const auto &local = *last;
    const auto &relations = last->relations;
    JsonValue out;
    if (!q.isMember("action"))
        out["prime_basis"] = local.primes.empty() ? JsonValue(Json::arrayValue) : texts(r, local.primes.front().prime);
    if (!q.isMember("action"))
        return out;
    if (q["action"] == "standard" || q["action"] == "standardize") {
        auto rows = read_basis(r, q["generators"]);
        rows.insert(rows.end(), relations.begin(), relations.end());
        auto contracted = texts(r, local.contract(rows));
        JsonValue request = q;
        request["relations"] = texts(r, local.contract(relations));
        if (q["action"] == "standard") {
            request["action"] = "standard-local";
            request["contraction"] = std::move(contracted);
        } else {
            request["generators"] = std::move(contracted);
        }
        return ring_presentation_operation(request);
    }
    auto read_fraction = [&](const JsonValue &value) {
        if (!value.isArray() || value.size() != 2 || !value[0].isString() || !value[1].isString())
            throw std::invalid_argument("Expected a numerator and denominator.");
        auto n = r.read(value[0].asString()), d = r.read(value[1].asString());
        if (!local.unit(d))
            throw std::invalid_argument("A localization denominator must be a unit (outside each specified prime).");
        return std::make_pair(std::move(n), std::move(d));
    };
    if (q["action"] == "homogeneous" || q["action"] == "ideal-equal") {
        auto left = read_basis(r,q["generators"]);
        auto contained = [&](const Basis &rows, Basis in) {
            if (rows.empty()) return true;
            in.insert(in.end(),relations.begin(),relations.end());
            auto gb = r.basis(in);
            return std::all_of(rows.begin(),rows.end(),[&](const Poly &f){return local.contains(gb,f);});
        };
        if (q["action"] == "homogeneous")
            return contained(inhomogeneous_parts(r,left,q["grading"]),left);
        auto right = read_basis(r,q["other_generators"]);
        return contained(left,right) && contained(right,left);
    }
    if (q["action"] == "contract" || q["action"] == "contains") {
        auto rows = read_basis(r,q["generators"]);
        rows.insert(rows.end(),relations.begin(),relations.end());
        if (q["action"] == "contract")
            return texts(r,local.contract(rows));
        return local.contains(r.basis(rows),r.read(q["polynomial"].asString()));
    }
    auto zero = [&](const Poly &f) { return local.contains(relations,f); };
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
    out["zero"] = relations == Basis{r.one()} || (!out["unit"].asBool() && zero(n));
    if (out["zero"].asBool()) {
        n = {};
        d = r.one();
    }
    out["numerator"] = r.text(r.remainder(n, relations));
    out["denominator"] = r.text(r.remainder(d, relations));
    return out;
}
} // namespace atlas::prime
