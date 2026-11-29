// Exact Euler characteristic with compact supports of a complex affine
// constructible set: the algorithm of engine/constructible_euler.py on FLINT
// polynomials.
//
// A closed set V(E) in the affine space of the variables that E involves is
// projected along one of them, v. Over a point of the base the fibre is the
// set of common roots of the equations as polynomials in v: the whole line
// (chi = 1), or the roots of their greatest common divisor g (chi = the number
// of distinct roots of g). The base is cut into pieces, each given by
// polynomials that vanish and polynomials that do not, on which the degrees of
// the polynomials in the Euclidean algorithm are constant; on such a piece a
// pseudo-remainder is a remainder up to a function without zeros, so g and
// gcd(g, g') have constant degrees there and chi of the part of V(E) over the
// piece is that number times chi of the piece. Additivity of chi gives the
// total; the pieces live in an affine space with one variable less.
//
// A condition is kept as the primitive squarefree polynomial with the same
// zeros, so that equal conditions are equal polynomials.
#include "device_rational.hpp"
#include "euler_lattice.hpp"
#include "groebner.hpp"
#include "polynomial_gcd.hpp"

#include <flint/fmpz_mpoly.h>
#include <flint/fmpz_mpoly_factor.h>
#include <flint/fmpz_mat.h>
#include <flint/fmpq.h>
#include <flint/fmpq_mpoly.h>
#include <flint/nmod.h>
#include <flint/nmod_mat.h>
#include <flint/ulong_extras.h>
#include <sstream>

#include <map>
#include <memory>
#include <utility>

namespace atlas {
namespace {

struct MP {
    fmpz_mpoly_t p;
    const fmpz_mpoly_ctx_struct* ctx;
    explicit MP(const fmpz_mpoly_ctx_struct* c) : ctx(c) { fmpz_mpoly_init(p, ctx); }
    MP(const MP& other) : ctx(other.ctx) {
        fmpz_mpoly_init(p, ctx);
        fmpz_mpoly_set(p, other.p, ctx);
    }
    MP(MP&& other) noexcept : ctx(other.ctx) {
        fmpz_mpoly_init(p, ctx);
        fmpz_mpoly_swap(p, other.p, ctx);
    }
    MP& operator=(MP other) noexcept {
        fmpz_mpoly_swap(p, other.p, ctx);
        return *this;
    }
    ~MP() { fmpz_mpoly_clear(p, ctx); }
    bool zero() const { return fmpz_mpoly_is_zero(p, ctx); }
    bool constant() const { return fmpz_mpoly_is_fmpz(p, ctx); }
};

// Sorted numbers of conditions.
using Set = std::vector<int>;

bool has(const Set& s, int id) { return std::binary_search(s.begin(), s.end(), id); }
Set with(const Set& s, int id) {
    Set out(s);
    const auto at = std::lower_bound(out.begin(), out.end(), id);
    if (at == out.end() || *at != id) out.insert(at, id);
    return out;
}
Set united(const Set& a, const Set& b) {
    Set out;
    std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out;
}
bool disjoint(const Set& a, const Set& b) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) return false;
        if (a[i] < b[j]) ++i;
        else ++j;
    }
    return true;
}

// Only store the nonzero coefficients. Specializing a leading coefficient
// to zero removes one term from the shared prefix.
using FibreTerm = std::pair<Z, MP>;
using FibreTerms = std::vector<FibreTerm>;
struct Uni {
    std::shared_ptr<const FibreTerms> terms;
    size_t len = 0;
    const FibreTerm& at(size_t i) const { return (*terms)[i]; }
    const Z& degree() const { return at(len - 1).first; }
    const MP& lead() const { return at(len - 1).second; }
};

struct PowerLess {
    bool operator()(const Z& a, const Z& b) const { return fmpz_cmp(&a.v, &b.v) < 0; }
};

Uni fibre_polynomial(FibreTerms terms) {
    const size_t count = terms.size();
    return {std::make_shared<const FibreTerms>(std::move(terms)), count};
}

// A piece of the base, and what a polynomial is on it; `some` false for zero.
struct Case {
    Uni g;
    bool some;
    Set z, u;
};

}  // namespace

struct Euler::State {
    fmpz_mpoly_ctx_t ctx;
    Ring R;
    int n;
    bool use_lattice = true;
    std::vector<MP> conditions;          // [0] is the constant 1
    std::vector<Set> support;            // the variables of each condition
    std::map<std::string, int> numbers;  // a condition -> its number
    std::map<std::string, int> seen;     // a polynomial -> the number of its condition
    std::map<Set, int> products;
    std::map<Set, Z> values;

    explicit State(const Ring& ring) : State(ring.n) { R = ring; }
    explicit State(int dimensions) : n(dimensions) {
        fmpz_mpoly_ctx_init(ctx, n, ORD_LEX);
        MP one(ctx);
        fmpz_mpoly_one(one.p, ctx);
        conditions.push_back(std::move(one));
        support.emplace_back();
    }
    ~State() {
        conditions.clear();
        fmpz_mpoly_ctx_clear(ctx);
    }

    MP make() const { return MP(ctx); }
    std::string key(const MP& f) const {
        char* text = fmpz_mpoly_get_str_pretty(f.p, nullptr, ctx);
        std::string out(text);
        flint_free(text);
        return out;
    }
    Set variables(const MP& f) const {
        Set names;
        Z degree;
        for (int v = 0; v < n; ++v) {
            fmpz_mpoly_degree_fmpz(&degree.v, f.p, v, ctx);
            if (fmpz_sgn(&degree.v) > 0) names.push_back(v);
        }
        return names;
    }
    MP gcd(const MP& a, const MP& b) const {
        MP g(ctx);
        if (!fmpz_mpoly_gcd(g.p, a.p, b.p, ctx)) integer_gcd_by_intersection(g.p,a.p,b.p,ctx);
        return g;
    }
    MP quotient(const MP& a, const MP& b) const {
        MP q(ctx);
        if (!fmpz_mpoly_divides(q.p, a.p, b.p, ctx)) throw Limit("A division was not exact.");
        return q;
    }
    MP product(const MP& a, const MP& b) const {
        MP out(ctx);
        fmpz_mpoly_mul(out.p, a.p, b.p, ctx);
        return out;
    }
    // Primitive, with positive leading coefficient.
    void normalize(MP& f) const {
        if (f.zero()) return;
        fmpz_mpoly_primitive_part(f.p, f.p, ctx);
        Z lead;
        fmpz_mpoly_get_term_coeff_fmpz(&lead.v, f.p, 0, ctx);
        if (fmpz_sgn(&lead.v) < 0) fmpz_mpoly_neg(f.p, f.p, ctx);
    }

    // The number of the condition "f = 0": -1 when f is zero (always true),
    // 0 when f is a nonzero constant (never true).
    int condition(const MP& f) {
        if (f.zero()) return -1;
        if (f.constant()) return 0;
        const std::string raw = key(f);
        const auto known = seen.find(raw);
        if (known != seen.end()) return known->second;
        // The squarefree part: f divided by the gcd of f and its derivatives.
        MP g(f), d(ctx);
        for (int v : variables(f)) {
            if (g.constant()) break;
            fmpz_mpoly_derivative(d.p, f.p, v, ctx);
            g = gcd(g, d);
        }
        MP s = g.constant() ? f : quotient(f, g);
        normalize(s);
        const std::string canonical = key(s);
        const auto found = numbers.find(canonical);
        int id;
        if (found != numbers.end()) {
            id = found->second;
        } else {
            id = static_cast<int>(conditions.size());
            support.push_back(variables(s));
            conditions.push_back(std::move(s));
            numbers.emplace(canonical, id);
        }
        seen.emplace(raw, id);
        return id;
    }
    // The condition that some polynomial of u vanishes.
    int forbidden(const Set& u) {
        const auto known = products.find(u);
        if (known != products.end()) return known->second;
        MP all(conditions[u[0]]);
        for (size_t i = 1; i < u.size(); ++i) all = product(all, conditions[u[i]]);
        const int id = condition(all);
        products.emplace(u, id);
        return id;
    }

    MP converted(const Poly& f) const {
        MP out(ctx);
        long e[MAX_VARIABLES];
        ulong exponents[MAX_VARIABLES];
        for (size_t i = 0; i < f.size(); ++i) {
            R.unpack(f.m.data() + i * R.stride, e);
            for (int v = 0; v < n; ++v) exponents[v] = static_cast<ulong>(e[v]);
            fmpz_mpoly_push_term_fmpz_ui(out.p, &f.c[i].v, exponents, ctx);
        }
        fmpz_mpoly_sort_terms(out.p, ctx);
        fmpz_mpoly_combine_like_terms(out.p, ctx);
        return out;
    }
    Set set_of(const std::vector<Poly>& ideal) {
        Set out;
        for (const Poly& f : ideal) {
            const int id = condition(converted(f));
            if (id >= 0) out = with(out, id);
        }
        return out;
    }

    // f as a polynomial in the variable v.
    Uni split(const MP& f, int v) const {
        fmpz_mpoly_univar_t u;
        fmpz_mpoly_univar_init(u, ctx);
        fmpz_mpoly_to_univar(u, f.p, v, ctx);
        FibreTerms terms;
        for (slong i = fmpz_mpoly_univar_length(u, ctx); i-- > 0;) {
            Z exponent;
            fmpz_set(&exponent.v, u->exps + i);
            MP coefficient(ctx);
            fmpz_mpoly_univar_swap_term_coeff(coefficient.p, u, i, ctx);
            terms.emplace_back(std::move(exponent), std::move(coefficient));
        }
        fmpz_mpoly_univar_clear(u, ctx);
        return fibre_polynomial(std::move(terms));
    }
    MP constant_term(const Uni& p) const {
        return p.len && fmpz_is_zero(&p.at(0).first.v) ? p.at(0).second : MP(ctx);
    }
    // Homogeneous evaluation at v = -p0/c. Skip gaps between successive
    // exponents, including leading powers common to all terms.
    std::optional<MP> substituted(const MP& q, int v, const MP& p0, const fmpz_t c) const {
        const Uni parts = split(q, v);
        if (!parts.len || fmpz_is_zero(&parts.degree().v)) return q;
        if (p0.zero()) return constant_term(parts);
        MP minus(ctx), result(parts.lead()), factor(ctx), term(ctx);
        fmpz_mpoly_neg(minus.p, p0.p, ctx);
        Z gap, distance, scalar;
        auto multiply_power = [&]() {
            if (!fmpz_mpoly_pow_fmpz(factor.p, minus.p, &gap.v, ctx)) return false;
            fmpz_mpoly_mul(result.p, result.p, factor.p, ctx);
            return true;
        };
        for (size_t k = parts.len - 1; k > 0; --k) {
            const auto& next = parts.at(k - 1);
            fmpz_sub(&gap.v, &parts.at(k).first.v, &next.first.v);
            if (!multiply_power()) return std::nullopt;
            fmpz_sub(&distance.v, &parts.degree().v, &next.first.v);
            if (!fmpz_pow_fmpz(&scalar.v, c, &distance.v)) return std::nullopt;
            fmpz_mpoly_scalar_mul_fmpz(term.p, next.second.p, &scalar.v, ctx);
            fmpz_mpoly_add(result.p, result.p, term.p, ctx);
        }
        gap = parts.at(0).first;
        if (!fmpz_is_zero(&gap.v) && !multiply_power()) return std::nullopt;
        return result;
    }

    Uni derivative(const Uni& g) const {
        FibreTerms d;
        for (size_t k = 0; k < g.len; ++k) {
            const auto& [power, coefficient] = g.at(k);
            if (fmpz_is_zero(&power.v)) continue;
            Z exponent;
            fmpz_sub_ui(&exponent.v, &power.v, 1);
            MP term(ctx);
            fmpz_mpoly_scalar_mul_fmpz(term.p, coefficient.p, &power.v, ctx);
            d.emplace_back(std::move(exponent), std::move(term));
        }
        return fibre_polynomial(std::move(d));
    }
    // A pseudo-remainder of a by b: lc(b)^k * a = q*b + r with deg r < deg b,
    // then divided by integers and by factors of lc(b) common to its
    // coefficients. Where lc(b) is not zero it is the remainder up to a
    // function without zeros.
    Uni remainder(const Uni& a, const Uni& b) const {
        std::map<Z, MP, PowerLess> coefficients(a.terms->begin(), a.terms->begin() + a.len);
        const Z& db = b.degree();
        const MP& lb = b.lead();
        const bool monic = fmpz_mpoly_equal_si(lb.p, 1, ctx);
        MP term(ctx);
        while (!coefficients.empty() && fmpz_cmp(&coefficients.rbegin()->first.v, &db.v) >= 0) {
            auto leading = coefficients.extract(std::prev(coefficients.end()));
            Z shift;
            fmpz_sub(&shift.v, &leading.key().v, &db.v);
            if (!monic)
                for (auto& entry : coefficients) fmpz_mpoly_mul(entry.second.p, entry.second.p, lb.p, ctx);
            for (size_t k = 0; k + 1 < b.len; ++k) {
                const auto& [power, coefficient] = b.at(k);
                Z target;
                fmpz_add(&target.v, &power.v, &shift.v);
                auto entry = coefficients.try_emplace(std::move(target), ctx).first;
                fmpz_mpoly_mul(term.p, leading.mapped().p, coefficient.p, ctx);
                MP& value = entry->second;
                fmpz_mpoly_sub(value.p, value.p, term.p, ctx);
                if (value.zero()) coefficients.erase(entry);
            }
        }
        if (coefficients.empty()) return fibre_polynomial({});
        FibreTerms r;
        for (auto& entry : coefficients) r.emplace_back(entry.first, std::move(entry.second));
        MP content(r[0].second);
        for (size_t k = 1; k < r.size() && !fmpz_mpoly_equal_si(content.p, 1, ctx); ++k)
            content = gcd(content, r[k].second);
        Z integer;
        for (slong i = 0; i < fmpz_mpoly_length(content.p, ctx); ++i) {
            Z coefficient;
            fmpz_mpoly_get_term_coeff_fmpz(&coefficient.v, content.p, i, ctx);
            fmpz_gcd(&integer.v, &integer.v, &coefficient.v);
        }
        if (!fmpz_is_one(&integer.v))
            for (auto& entry : r) fmpz_mpoly_scalar_divexact_fmpz(entry.second.p, entry.second.p, &integer.v, ctx);
        normalize(content);
        while (!content.constant() && !lb.constant()) {
            MP common = gcd(content, lb);
            normalize(common);
            if (common.constant()) break;
            for (auto& entry : r) entry.second = quotient(entry.second, common);
            content = quotient(content, common);
        }
        return fibre_polynomial(std::move(r));
    }

    // The pieces of the piece (z, u) on which p has a constant degree.
    std::vector<Case> degrees(Uni p, Set z, Set u) {
        std::vector<Case> out;
        while (p.len > 0) {
            const int c = condition(p.lead());
            if (!has(z, c)) {
                if (c == 0 || has(u, c)) {
                    out.push_back({p, true, z, u});
                    return out;
                }
                out.push_back({p, true, z, with(u, c)});
                z = with(z, c);
            }
            // On what is left the leading coefficient vanishes.
            --p.len;
        }
        out.push_back({p, false, z, u});
        return out;
    }
    // The pieces of (z, u) with the greatest common divisor of the
    // polynomials on each, up to a function without zeros.
    std::vector<Case> gcd_cases(std::vector<Uni> polynomials, Set z, Set u) {
        struct Todo {
            Uni g;
            bool some;
            std::vector<Uni> pending;
            Set z, u;
        };
        std::vector<Case> out;
        std::vector<Todo> todo;
        todo.push_back({Uni(), false, std::move(polynomials), std::move(z), std::move(u)});
        while (!todo.empty()) {
            Todo t = std::move(todo.back());
            todo.pop_back();
            if (t.pending.empty()) {
                out.push_back({t.g, t.some, t.z, t.u});
                continue;
            }
            const Uni p = t.pending[0];
            const std::vector<Uni> rest(t.pending.begin() + 1, t.pending.end());
            for (Case& h : degrees(p, t.z, t.u)) {
                if (!h.some) {
                    todo.push_back({t.g, t.some, rest, h.z, h.u});
                } else if (fmpz_is_zero(&h.g.degree().v)) {
                    out.push_back(h);
                } else if (!t.some) {
                    todo.push_back({h.g, true, rest, h.z, h.u});
                } else {
                    const bool first = fmpz_cmp(&t.g.degree().v, &h.g.degree().v) >= 0;
                    const Uni& a = first ? t.g : h.g;
                    const Uni& b = first ? h.g : t.g;
                    std::vector<Uni> pending;
                    pending.push_back(remainder(a, b));
                    pending.insert(pending.end(), rest.begin(), rest.end());
                    todo.push_back({b, true, std::move(pending), h.z, h.u});
                }
            }
        }
        return out;
    }

    // chi of the points of the affine space of `variables` where the
    // polynomials of z vanish and those of u do not.
    Z open_part(const Set& z, const Set& u) {
        if (has(z, 0) || !disjoint(z, u)) return {};
        // Keep a coordinate hyperplane separate from higher-degree holes.
        // Its closed part fixes that coordinate to zero in the remaining
        // equations, whereas multiplying the holes raises their degrees.
        if (u.size() > 1 && u.size() <= 5) {
            for (int id : u) {
                if (support[id].size() != 1 || fmpz_mpoly_length(conditions[id].p, ctx) != 1) continue;
                Set rest = u;
                rest.erase(std::lower_bound(rest.begin(), rest.end(), id));
                auto value = open_part(z, rest);
                const auto hyperplane = open_part(with(z, id), rest);
                fmpz_sub(&value.v, &value.v, &hyperplane.v);
                return value;
            }
        }
        Z value = closed(z);
        if (!u.empty()) {
            const auto excluded = closed(with(z, forbidden(u)));
            fmpz_sub(&value.v, &value.v, &excluded.v);
        }
        return value;
    }
    // Free affine coordinates contribute one. The equations alone index the
    // cache: they determine the active coordinate set in every projection.
    Z closed(const Set& equations) {
        if (has(equations, 0)) return {};
        if (equations.empty()) { Z one; fmpz_one(&one.v); return one; }
        const auto known = values.find(equations);
        if (known != values.end()) return known->second;
        Set names;
        for (int id : equations) names = united(names, support[id]);
        // Equations on disjoint coordinate sets define a Cartesian product.
        // Split the connected components of the variable/equation incidence graph.
        std::map<int, Set> groups;
        if (equations.size() > 1 && names.size() > 1) {
            std::vector<int> parent(n, -1);
            auto root = [&](int v) {
                while (parent[v] >= 0) {
                    if (parent[parent[v]] >= 0) parent[v] = parent[parent[v]];
                    v = parent[v];
                }
                return v;
            };
            for (int id : equations) {
                const auto& vars = support[id];
                for (int v : vars) {
                    int a = root(vars.front()), b = root(v);
                    if (a != b) parent[b] = a;
                }
            }
            for (int id : equations) groups[root(support[id].front())].push_back(id);
        }
        Z value;
        if (groups.size() <= 1) value = projected(names, equations);
        else {
            fmpz_one(&value.v);
            for (const auto& group : groups) {
                auto factor = closed(group.second);
                fmpz_mul(&value.v, &value.v, &factor.v);
                if (fmpz_is_zero(&value.v)) break;
            }
        }
        values.emplace(equations, value);
        return value;
    }
    bool lattice_projection(const Set& names, const Set& ids, Z& value) const {
        if (!use_lattice || names.size() < 2 || names.size() > 5) return false;
        local::Basis equations;
        std::vector<Z> exponents(n);
        std::vector<fmpz*> pointers;
        for (Z& a : exponents) pointers.push_back(&a.v);
        for (int id : ids) {
            const MP& f = conditions[id];
            local::Polynomial equation;
            for (slong i = 0; i < fmpz_mpoly_length(f.p, ctx); ++i) {
                fmpz_mpoly_get_term_exp_fmpz(pointers.data(), f.p, i, ctx);
                local::Powers powers(names.size());
                for (size_t j = 0; j < names.size(); ++j)
                    fmpz_get_mpz(powers[j].get_mpz_t(), &exponents[names[j]].v);
                Z coefficient;
                fmpz_mpoly_get_term_coeff_fmpz(&coefficient.v, f.p, i, ctx);
                mpz_class integer;
                fmpz_get_mpz(integer.get_mpz_t(), &coefficient.v);
                equation.emplace(std::move(powers), integer);
            }
            equations.push_back(std::move(equation));
        }
        if (!torus_lattice_compresses(names.size(), equations)) return false;
        const auto result = coordinate_torus_euler(names.size(), equations);
        fmpz_set_mpz(&value.v, result.get_mpz_t());
        return true;
    }

    Z projected(const Set& names, const Set& equations) {
        if (names.size() == 1) {
            MP g(conditions[static_cast<size_t>(equations[0])]);
            for (size_t i = 1; i < equations.size(); ++i) g = gcd(g, conditions[static_cast<size_t>(equations[i])]);
            Z count;
            fmpz_mpoly_degree_fmpz(&count.v, g.p, names[0], ctx);
            return count;
        }
        // An equation c*v + p0 with c a nonzero constant removes v: first those
        // that give v a value, then any.
        for (int pass = 0; pass < 2; ++pass) {
            for (int id : equations) {
                const MP& p = conditions[static_cast<size_t>(id)];
                const auto& here = support[static_cast<size_t>(id)];
                if (pass == 0 && here.size() != 1) continue;
                for (int v : names) {
                    Z degree;
                    fmpz_mpoly_degree_fmpz(&degree.v, p.p, v, ctx);
                    if (!fmpz_is_one(&degree.v)) continue;
                    const Uni parts = split(p, v);
                    if (!parts.lead().constant()) continue;
                    Z c;
                    fmpz_mpoly_get_fmpz(&c.v, parts.lead().p, ctx);
                    const MP p0 = constant_term(parts);
                    std::vector<MP> replacements;
                    for (int other : equations) {
                        if (other == id) continue;
                        auto value = substituted(conditions[static_cast<size_t>(other)],v,p0,&c.v);
                        if (!value) break;
                        replacements.push_back(std::move(*value));
                    }
                    // A refused expansion leaves the general projection available.
                    if (replacements.size()+1 != equations.size()) continue;
                    Set remaining;
                    for (const MP& value:replacements) {
                        const int next = condition(value);
                        if (next >= 0) remaining = with(remaining, next);
                    }
                    return closed(remaining);
                }
            }
        }
        // Project A*v^2+B*v+C on the base. Two projective roots are
        // counted with a loss of one on the discriminant and one more
        // at infinity on A=0. The exceptional zero polynomial is added
        // back once for its entire affine-line fibre.
        if (equations.size() == 1) {
            const MP& polynomial = conditions[equations.front()];
            for (int v : names) {
                Z degree;
                fmpz_mpoly_degree_fmpz(&degree.v, polynomial.p, v, ctx);
                if (!fmpz_equal_si(&degree.v, 2)) continue;
                const Uni fibre = split(polynomial, v);
                MP a = fibre.lead(), b(ctx), c = constant_term(fibre);
                for (size_t i = 0; i < fibre.len; ++i)
                    if (fmpz_is_one(&fibre.at(i).first.v)) b = fibre.at(i).second;
                MP d = product(a, c);
                fmpz_mpoly_scalar_mul_si(d.p, d.p, 4, ctx);
                auto linear_square = product(b, b);
                fmpz_mpoly_sub(d.p, linear_square.p, d.p, ctx);
                const int ai = condition(a), di = condition(d);
                Z result;
                fmpz_set_ui(&result.v, 2);
                auto value = closed(ai < 0 ? Set{} : Set{ai});
                fmpz_sub(&result.v, &result.v, &value.v);
                value = closed(di < 0 ? Set{} : Set{di});
                fmpz_sub(&result.v, &result.v, &value.v);
                if (!a.constant() && (b.zero() || !b.constant()) && (c.zero() || !c.constant())) {
                    Set all;
                    for (int id : {ai, condition(b), condition(c)})
                        if (id >= 0) all = with(all, id);
                    value = closed(all);
                    fmpz_add(&result.v, &result.v, &value.v);
                }
                return result;
            }
        }
        Z torus_sum;
        if (lattice_projection(names, equations, torus_sum)) return torus_sum;
        // The projection along the variable of least degree.
        int variable = names[0];
        Z least_max, least_sum;
        fmpz_set_si(&least_max.v, -1);
        for (int v : names) {
            Z maximum, sum, degree;
            for (int id : equations) {
                fmpz_mpoly_degree_fmpz(&degree.v, conditions[id].p, v, ctx);
                if (fmpz_cmp(&degree.v, &maximum.v) > 0) maximum = degree;
                fmpz_add(&sum.v, &sum.v, &degree.v);
            }
            const int cmp = fmpz_cmp(&maximum.v, &least_max.v);
            if (fmpz_sgn(&least_max.v) < 0 || cmp < 0 || (cmp == 0 && fmpz_cmp(&sum.v, &least_sum.v) < 0)) {
                least_max = maximum;
                least_sum = sum;
                variable = v;
            }
        }
        std::vector<Uni> fibre;
        Set below;
        for (int id : equations) {
            if (has(support[static_cast<size_t>(id)], variable)) fibre.push_back(split(conditions[static_cast<size_t>(id)], variable));
            else below = with(below, id);
        }
        Z value;
        for (const Case& piece : gcd_cases(fibre, below, Set())) {
            if (!piece.some || fmpz_is_one(&piece.g.degree().v)) {
                const auto part = open_part(piece.z, piece.u);
                fmpz_add(&value.v, &value.v, &part.v);
            } else if (fmpz_cmp_si(&piece.g.degree().v, 1) > 0) {
                std::vector<Uni> pair = {piece.g, derivative(piece.g)};
                for (const Case& repeated : gcd_cases(pair, piece.z, piece.u)) {
                    if (!repeated.some) throw Limit("A polynomial of known degree became zero.");
                    const auto part = open_part(repeated.z, repeated.u);
                    Z count;
                    fmpz_sub(&count.v, &piece.g.degree().v, &repeated.g.degree().v);
                    fmpz_addmul(&value.v, &part.v, &count.v);
                }
            }
        }
        return value;
    }
    Z integrate(const Set& closed_set, const std::vector<Set>& exclusions);
};

// Indicator inclusion-exclusion for nonprincipal excluded ideals.
Z Euler::State::integrate(const Set& closed_set, const std::vector<Set>& exclusions) {
    std::map<Set, Z> pieces;
    fmpz_one(&pieces[closed_set].v);
    Set inequations;
    for (const Set& forbidden : exclusions) {
        if (forbidden.empty()) return {};
        if (has(forbidden, 0)) continue;
        if (forbidden.size() == 1) {
            inequations = with(inequations, forbidden[0]);
            continue;
        }
        // The indicator of X minus V(I) is that of X minus that of X and V(I).
        std::map<Set, Z> next(pieces);
        for (const auto& piece : pieces) {
            auto& weight = next[united(piece.first, forbidden)];
            fmpz_sub(&weight.v, &weight.v, &piece.second.v);
        }
        pieces.clear();
        for (const auto& piece : next)
            if (!fmpz_is_zero(&piece.second.v)) pieces.insert(piece);
    }
    Z total;
    for (const auto& piece : pieces) {
        const auto chi = open_part(piece.first, inequations);
        fmpz_addmul(&total.v, &piece.second.v, &chi.v);
    }
    return total;
}

Euler::Euler(const Ring& R) : state_(new State(R)) {}
Euler::~Euler() { delete state_; }

Z Euler::characteristic(const std::vector<Poly>& equations, const std::vector<std::vector<Poly>>& excluded) {
    std::vector<Set> exclusions;
    for (const auto& ideal : excluded) exclusions.push_back(state_->set_of(ideal));
    return state_->integrate(state_->set_of(equations), exclusions);
}

// External FLINT presentation. It avoids the variable and degree limits of
// packed Groebner monomials when an Euler integral needs no such basis.
Z Euler::from_text(const std::string& input, bool use_lattice) {
    std::istringstream in(input);
    std::string header;
    if (!std::getline(in, header)) throw std::invalid_argument("Expected coordinate names.");
    std::istringstream names_in(header);
    std::vector<std::string> names;
    for (std::string name; names_in >> name;) names.push_back(name);
    if (names.empty() || names.size() > INT_MAX) throw Limit("Invalid Euler dimension.");
    std::vector<const char*> printed;
    for (const auto& name : names) printed.push_back(name.c_str());
    State state(static_cast<int>(names.size()));
    state.use_lattice = use_lattice;
    struct Reader {
        fmpq_mpoly_ctx_t ctx;
        fmpq_mpoly_t f;
        explicit Reader(int n) { fmpq_mpoly_ctx_init(ctx, n, ORD_LEX); fmpq_mpoly_init(f, ctx); }
        ~Reader() { fmpq_mpoly_clear(f, ctx); fmpq_mpoly_ctx_clear(ctx); }
    } reader(state.n);
    auto ideal = [&](size_t count) {
        Set ids;
        for (size_t i = 0; i < count; ++i) {
            std::string row;
            if (!std::getline(in, row) || fmpq_mpoly_set_str_pretty(reader.f, row.c_str(), printed.data(), reader.ctx))
                throw std::invalid_argument("Invalid Euler condition.");
            MP f(state.ctx);
            fmpz_mpoly_set(f.p, reader.f->zpoly, state.ctx);
            const int id = state.condition(f);
            if (id >= 0) ids = with(ids, id);
        }
        return ids;
    };
    if (!std::getline(in, header)) throw std::invalid_argument("Expected Euler ideal sizes.");
    std::istringstream sizes(header);
    size_t count;
    if (!(sizes >> count)) throw std::invalid_argument("Missing Euler equations.");
    const Set closed = ideal(count);
    std::vector<Set> excluded;
    while (sizes >> count) excluded.push_back(ideal(count));
    return state.integrate(closed, excluded);
}

namespace {

struct ModMatrix {
    nmod_mat_t a;
    ModMatrix(slong rows, slong cols, ulong p) { nmod_mat_init(a, rows, cols, p); }
    ~ModMatrix() { nmod_mat_clear(a); }
    ModMatrix(const ModMatrix&) = delete;
    ModMatrix& operator=(const ModMatrix&) = delete;
};

// The bounded logarithmic differential equation of a squarefree plane
// polynomial f of bidegree (m,n): f(g_y-h_x)-g f_y+h f_x = 0 with
// deg(g) <= (m-1,n) and deg(h) <= (m,n-1) coordinatewise. Column c holds the
// image of one numerator monomial, a sum of terms of f with integer factors.
class LogarithmicSystem {
public:
    LogarithmicSystem(const MP& f, int x, int y, long m, long n)
        : m_(m), n_(n), rows_(4 * m * n), cols_(m * (n + 1) + (m + 1) * n), columns_(cols_) {
        const slong length = fmpz_mpoly_length(f.p, f.ctx);
        coefficients_.resize(static_cast<size_t>(length));
        long exponents[MAX_VARIABLES];
        for (slong t = 0; t < length; ++t) {
            fmpz_mpoly_get_term_exp_si(exponents, f.p, t, f.ctx);
            fmpz* c = &coefficients_[static_cast<size_t>(t)].v;
            fmpz_mpoly_get_term_coeff_fmpz(c, f.p, t, f.ctx);
            const long a = exponents[x], b = exponents[y];
            powers_.emplace_back(a, b);
            bits_ = std::max<flint_bitcnt_t>(bits_, fmpz_bits(c) + FLINT_BIT_COUNT(static_cast<ulong>(std::max(m, n))));
            size_t column = 0;
            for (long i = 0; i < m; ++i)
                for (long j = 0; j <= n; ++j, ++column)
                    if (j != b) columns_[column].push_back({(a+i)*2*n+b+j-1, t, j-b});
            for (long i = 0; i <= m; ++i)
                for (long j = 0; j < n; ++j, ++column)
                    if (a != i) columns_[column].push_back({(a+i-1)*2*n+b+j, t, a-i});
        }
    }

    // The nullity, which is at least one: (g,h) = (f_x,f_y) is a solution.
    // Reduction modulo p can only lower the rank. Nullity one modulo p, with
    // that solution checked exactly, therefore certifies nullity one over Q.
    // A larger nullity k modulo p is certified by k independent rational
    // solutions, lifted p-adically from the LU factorization modulo p and
    // checked exactly. Otherwise the rank is computed exactly over Z.
    long nullity() const {
        for (const ulong p : primes()) {
            ModMatrix matrix(rows_, cols_, p);
            residues(matrix.a);
            std::vector<slong> order(static_cast<size_t>(rows_)), pivots(static_cast<size_t>(cols_));
            const slong rank = nmod_mat_lu_with_pivots(order.data(), pivots.data(), matrix.a);
            const slong k = cols_ - rank;
            if (k == 1) {
                if (gradient_solves()) return 1;
                break;
            }
            if (k < 2 || rank == 0) break;
            const auto outcome = lift(matrix.a, order, pivots, rank);
            if (outcome == Lift::certified) return k;
            if (outcome == Lift::undecided) break;
            // Unlucky prime: the rank over Q is larger. Try another one.
        }
        return exact_nullity();
    }

private:
    struct Entry {
        long row;
        slong term;
        long scale;
    };
    enum class Lift { certified, unlucky, undecided };

    long m_, n_, rows_, cols_;
    std::vector<Z> coefficients_;
    std::vector<std::pair<long, long>> powers_;
    std::vector<std::vector<Entry>> columns_;
    flint_bitcnt_t bits_ = 0;  // a bound for the entries of the matrix

    // Word-size primes of 26 bits keep the modular elimination in FLINT's
    // fastest arithmetic. An unlucky one costs another factorization.
    static const std::vector<ulong>& primes() {
        static const std::vector<ulong> list = [] {
            std::vector<ulong> found{n_nextprime(UWORD(1) << 25, 1)};
            found.push_back(n_nextprime(found.back(), 1));
            return found;
        }();
        return list;
    }

    void value(fmpz_t out, const Entry& e) const { fmpz_mul_si(out, &coefficients_[static_cast<size_t>(e.term)].v, e.scale); }

    void residues(nmod_mat_t matrix) const {
        const nmod_t mod = matrix->mod;
        std::vector<ulong> reduced;
        for (const auto& c : coefficients_) reduced.push_back(fmpz_get_nmod(&c.v, mod));
        for (size_t column = 0; column < columns_.size(); ++column)
            for (const auto& e : columns_[column]) {
                ulong scale = static_cast<ulong>(e.scale < 0 ? -e.scale : e.scale) % mod.n;
                if (e.scale < 0) scale = nmod_neg(scale, mod);
                ulong& entry = nmod_mat_entry(matrix, e.row, static_cast<slong>(column));
                entry = nmod_add(entry, nmod_mul(reduced[static_cast<size_t>(e.term)], scale, mod), mod);
            }
    }

    // Whether A*D vanishes on the rows with where[row] >= 0 and on the others,
    // for the n x k integer matrix D stored by rows.
    std::pair<bool, bool> vanishes(const std::vector<Z>& d, slong k, const std::vector<slong>& where) const {
        std::vector<Z> image(static_cast<size_t>(rows_ * k));
        Z entry;
        for (size_t column = 0; column < columns_.size(); ++column)
            for (slong c = 0; c < k; ++c) {
                const fmpz* scale = &d[column * static_cast<size_t>(k) + static_cast<size_t>(c)].v;
                if (fmpz_is_zero(scale)) continue;
                for (const auto& e : columns_[column]) {
                    value(&entry.v, e);
                    fmpz_addmul(&image[static_cast<size_t>(e.row * k + c)].v, &entry.v, scale);
                }
            }
        bool pivot = true, rest = true;
        for (long row = 0; row < rows_; ++row)
            for (slong c = 0; c < k; ++c)
                if (!fmpz_is_zero(&image[static_cast<size_t>(row * k + c)].v))
                    (where.empty() || where[static_cast<size_t>(row)] < 0 ? rest : pivot) = false;
        return {pivot, rest};
    }

    // (g,h) = (f_x,f_y), a nonzero solution since m > 0.
    bool gradient_solves() const {
        std::vector<Z> gradient(static_cast<size_t>(cols_));
        for (size_t t = 0; t < powers_.size(); ++t) {
            const auto [a, b] = powers_[t];
            if (a > 0) fmpz_addmul_si(&gradient[static_cast<size_t>((a-1)*(n_+1)+b)].v, &coefficients_[t].v, a);
            if (b > 0) fmpz_addmul_si(&gradient[static_cast<size_t>(m_*(n_+1)+a*n_+b-1)].v, &coefficients_[t].v, b);
        }
        const auto [pivot, rest] = vanishes(gradient, 1, {});
        return pivot && rest;
    }

    // Write A modulo p as P*A = L*U and let B and C be the pivot rows of A at
    // the r pivot and k nonpivot columns. B is invertible modulo p, hence over
    // Q, and Dixon's p-adic lifting of B*X = C uses only the factors L and U.
    // Rational reconstruction gives candidates X = N/d. The columns of D with
    // d at a nonpivot column and -N at the pivot columns are independent; when
    // A*D = 0 exactly they certify nullity k. If D annihilates the pivot rows
    // but not the others, X is the exact solution and p was unlucky.
    Lift lift(nmod_mat_t factors, const std::vector<slong>& order, const std::vector<slong>& pivots, slong r) const {
        const ulong p = factors->mod.n;
        const slong k = cols_ - r;
        const size_t size = static_cast<size_t>(r * k);
        std::vector<slong> where(static_cast<size_t>(rows_), -1);
        for (slong i = 0; i < r; ++i) where[static_cast<size_t>(order[static_cast<size_t>(i)])] = i;
        nmod_mat_t lower;
        nmod_mat_window_init(lower, factors, 0, 0, r, r);
        ModMatrix upper(r, r, p), rhs(r, k, p), middle(r, k, p), digits(r, k, p);
        for (slong i = 0; i < r; ++i)
            for (slong j = i; j < r; ++j)
                nmod_mat_entry(upper.a, i, j) = nmod_mat_entry(factors, i, pivots[static_cast<size_t>(j)]);
        // B by columns, and the residual, starting from C.
        std::vector<std::vector<std::pair<slong, Z>>> b(static_cast<size_t>(r));
        std::vector<Z> residual(size), solution(size);
        Z entry;
        for (slong j = 0; j < cols_; ++j) {
            const slong column = pivots[static_cast<size_t>(j)];
            for (const auto& e : columns_[static_cast<size_t>(column)]) {
                const slong i = where[static_cast<size_t>(e.row)];
                if (i < 0) continue;
                value(&entry.v, e);
                if (j < r) b[static_cast<size_t>(j)].emplace_back(i, entry);
                else fmpz_add(&residual[static_cast<size_t>(i * k + j - r)].v, &residual[static_cast<size_t>(i * k + j - r)].v, &entry.v);
            }
        }
        const flint_bitcnt_t budget = 1024 + 8 * bits_;
        Z modulus;
        fmpz_one(&modulus.v);
        Lift outcome = Lift::undecided;
        while (fmpz_bits(&modulus.v) < budget) {
            for (slong i = 0; i < r; ++i)
                for (slong c = 0; c < k; ++c)
                    nmod_mat_entry(rhs.a, i, c) = fmpz_fdiv_ui(&residual[static_cast<size_t>(i * k + c)].v, p);
            nmod_mat_solve_tril(middle.a, lower, rhs.a, 1);
            nmod_mat_solve_triu(digits.a, upper.a, middle.a, 0);
            for (slong j = 0; j < r; ++j)
                for (slong c = 0; c < k; ++c) {
                    const ulong digit = nmod_mat_entry(digits.a, j, c);
                    if (!digit) continue;
                    fmpz_addmul_ui(&solution[static_cast<size_t>(j * k + c)].v, &modulus.v, digit);
                    for (const auto& [i, v] : b[static_cast<size_t>(j)])
                        fmpz_submul_ui(&residual[static_cast<size_t>(i * k + c)].v, &v.v, digit);
                }
            for (auto& x : residual) fmpz_divexact_ui(&x.v, &x.v, p);
            fmpz_mul_ui(&modulus.v, &modulus.v, p);
            outcome = certify(solution, modulus, pivots, r, where);
            if (outcome != Lift::undecided) break;
        }
        nmod_mat_window_clear(lower);
        return outcome;
    }

    Lift certify(const std::vector<Z>& solution, const Z& modulus, const std::vector<slong>& pivots, slong r,
                 const std::vector<slong>& where) const {
        const slong k = cols_ - r;
        Z bound, a, numerator, denominator, common;
        fmpz_fdiv_q_2exp(&bound.v, &modulus.v, 1);
        fmpz_sqrt(&bound.v, &bound.v);
        fmpz_one(&common.v);
        std::vector<Z> numerators(solution.size());
        for (size_t e = 0; e < solution.size(); ++e) {
            fmpz_mul(&a.v, &common.v, &solution[e].v);
            fmpz_smod(&a.v, &a.v, &modulus.v);
            if (fmpz_cmpabs(&a.v, &bound.v) <= 0) {
                fmpz_swap(&numerators[e].v, &a.v);
                continue;
            }
            fmpz_mod(&a.v, &a.v, &modulus.v);
            if (!_fmpq_reconstruct_fmpz(&numerator.v, &denominator.v, &a.v, &modulus.v)) return Lift::undecided;
            fmpz_mul(&common.v, &common.v, &denominator.v);
            if (fmpz_cmp(&common.v, &bound.v) > 0) return Lift::undecided;
            for (size_t earlier = 0; earlier < e; ++earlier)
                fmpz_mul(&numerators[earlier].v, &numerators[earlier].v, &denominator.v);
            fmpz_swap(&numerators[e].v, &numerator.v);
        }
        std::vector<Z> kernel(static_cast<size_t>(cols_ * k));
        for (slong c = 0; c < k; ++c) {
            fmpz_set(&kernel[static_cast<size_t>(pivots[static_cast<size_t>(r + c)] * k + c)].v, &common.v);
            for (slong i = 0; i < r; ++i)
                fmpz_neg(&kernel[static_cast<size_t>(pivots[static_cast<size_t>(i)] * k + c)].v,
                         &numerators[static_cast<size_t>(i * k + c)].v);
        }
        const auto [pivot, rest] = vanishes(kernel, k, where);
        if (!pivot) return Lift::undecided;
        return rest ? Lift::certified : Lift::unlucky;
    }

    long exact_nullity() const {
        fmpz_mat_t matrix;
        fmpz_mat_init(matrix, rows_, cols_);
        Z entry;
        for (size_t column = 0; column < columns_.size(); ++column)
            for (const auto& e : columns_[column]) {
                value(&entry.v, e);
                fmpz_add(fmpz_mat_entry(matrix, e.row, static_cast<slong>(column)),
                         fmpz_mat_entry(matrix, e.row, static_cast<slong>(column)), &entry.v);
            }
        const long count = cols_ - rational::rank(matrix);
        fmpz_mat_clear(matrix);
        return count;
    }
};

}  // namespace

// Number of absolute factors of a squarefree plane polynomial: the nullity of
// its bounded logarithmic differential equation.
static long absolute_factors(const MP& f, int x, int y) {
    const auto ctx = f.ctx;
    const long m = fmpz_mpoly_degree_si(f.p, x, ctx);
    const long n = fmpz_mpoly_degree_si(f.p, y, ctx);
    if (m == 0 || n == 0) return m + n;
    const long rows = 4 * m * n, cols = m * (n + 1) + (m + 1) * n;
    if (rows > 2000000 / cols) throw Limit("The absolute factor matrix exceeds the exact rank budget.");
    return LogarithmicSystem(f, x, y, m, n).nullity();
}

std::pair<long, long> Euler::plane_components(const Poly& equation, int x, int y,
        const std::vector<Poly>& region, const std::vector<std::vector<Poly>>& removed) {
    State& s = *state_;
    const MP f = s.converted(equation);
    const int id = s.condition(f);
    if (id < 0) throw Limit("Expected a nonzero plane equation.");
    if (id == 0) return {0, 0};
    struct Factors {
        fmpz_mpoly_factor_t list;
        const fmpz_mpoly_ctx_struct* ctx;
        explicit Factors(const fmpz_mpoly_ctx_struct* c) : ctx(c) { fmpz_mpoly_factor_init(list, ctx); }
        ~Factors() { fmpz_mpoly_factor_clear(list, ctx); }
    } factors(s.ctx);
    if (!fmpz_mpoly_factor(factors.list, s.conditions[id].p, s.ctx)) throw Limit("Plane factorization failed.");
    long geometric = 0, rational = 0;
    for (slong i = 0; i < fmpz_mpoly_factor_length(factors.list, s.ctx); ++i) {
        MP factor(s.ctx), quotient(s.ctx);
        fmpz_mpoly_factor_get_base(factor.p, factors.list, i, s.ctx);
        auto vanishes = [&](const std::vector<Poly>& equations) {
            return std::all_of(equations.begin(), equations.end(), [&](const Poly& g) {
                return fmpz_mpoly_divides(quotient.p, s.converted(g).p, factor.p, s.ctx);
            });
        };
        if (!vanishes(region) || std::any_of(removed.begin(), removed.end(), vanishes)) continue;
        ++rational;
        geometric += absolute_factors(factor, x, y);
    }
    return {geometric, rational};
}

}  // namespace atlas

extern "C" char* atlas_euler(const char* input, size_t length) noexcept {
    try {
        const auto chi = atlas::Euler::from_text(std::string(input, length));
        char* decimal = fmpz_get_str(nullptr, 10, &chi.v);
        char* answer = atlas::copy_text(decimal);
        flint_free(decimal);
        return answer;
    } catch (const std::exception& e) {
        atlas::set_error(e.what());
    } catch (...) {
        atlas::set_error("Unknown Euler characteristic failure.");
    }
    return nullptr;
}
