#include "prime_ideals.hpp"
#include "small_finite_basis.hpp"
#include "ring_presentation.hpp"
#include "local_monomial.hpp"
#include "primary_decomposition.hpp"
#include "local_io.hpp"
#include "flint_polynomial.hpp"
#include <flint/fmpz_mod_mpoly_factor.h>
#include <algorithm>

namespace atlas::prime {
namespace {
struct Context {
    fmpz_mod_mpoly_ctx_t ctx;
    explicit Context(const AffineRing &ring) {
        Z p;
        fmpz_set_mpz(&p.v, ring.field->modulus().get_mpz_t());
        fmpz_mod_mpoly_ctx_init(ctx, ring.names.size(), ORD_LEX, &p.v);
    }
    ~Context() { fmpz_mod_mpoly_ctx_clear(ctx); }
    Context(const Context &) = delete;
};
struct Element {
    fmpz_mod_mpoly_t v;
    const Context &c;
    explicit Element(const Context &c) : c(c) { fmpz_mod_mpoly_init(v, c.ctx); }
    ~Element() { fmpz_mod_mpoly_clear(v, c.ctx); }
    Element(const Element &) = delete;
    void assign(const Poly &f) {
        Exponents e(fmpz_mod_mpoly_ctx_nvars(c.ctx));
        Z k;
        fmpz_mod_mpoly_zero(v, c.ctx);
        for (const auto &[term, a] : f) {
            for (size_t j = 0; j < term.size(); ++j)
                fmpz_set_mpz(e.entries[j], term[j].get_mpz_t());
            fmpz_set_mpz(&k.v, mpq_numref(a.get_mpq_t()));
            fmpz_mod_mpoly_set_coeff_fmpz_fmpz(v, &k.v, e.entries.data(), c.ctx);
        }
    }
};
Poly extract(const fmpz_mod_mpoly_t f, const Context &c) {
    Poly result;
    Exponents e(fmpz_mod_mpoly_ctx_nvars(c.ctx));
    Z k;
    for (slong i = 0; i < fmpz_mod_mpoly_length(f, c.ctx); ++i) {
        fmpz_mod_mpoly_get_term_exp_fmpz(e.entries.data(), f, i, c.ctx);
        Powers term(e.entries.size());
        for (size_t j = 0; j < term.size(); ++j)
            fmpz_get_mpz(term[j].get_mpz_t(), e.entries[j]);
        fmpz_mod_mpoly_get_term_coeff_fmpz(&k.v, f, i, c.ctx);
        mpz_class coefficient;
        fmpz_get_mpz(coefficient.get_mpz_t(), &k.v);
        result.emplace(std::move(term), coefficient);
    }
    return result;
}
struct Vector {
    fmpz_mod_mpoly_vec_t v;
    const Context &c;
    explicit Vector(const Context &c) : c(c) { fmpz_mod_mpoly_vec_init(v, 0, c.ctx); }
    ~Vector() { fmpz_mod_mpoly_vec_clear(v, c.ctx); }
    Vector(const Vector &) = delete;
};

} // namespace
std::string AffineRing::text(const Poly &f) const {
    if (!extension)
        return local::format_polynomial(f, names);
    auto symbols = names;
    symbols.push_back(extension->name);
    return local::format_polynomial(extension->expand(f), symbols);
}
mpq_class AffineRing::product(const mpq_class &a, const mpq_class &b) const {
    if (!field)
        return a * b;
    return extension ? extension->multiply(a.get_num(), b.get_num()) : field->residue(a * b);
}
mpq_class AffineRing::subtract(const mpq_class &a, const mpq_class &b) const {
    if (!field)
        return a - b;
    return extension ? extension->add(a.get_num(), b.get_num(), true) : field->residue(a - b);
}
mpq_class AffineRing::divide(const mpq_class &a, const mpq_class &b) const {
    if (!field)
        return a / b;
    return extension ? extension->multiply(a.get_num(), extension->inverse(b.get_num()))
                     : field->residue(a / b);
}
void AffineRing::accumulate(Poly &f, const Powers &e, const mpq_class &c) const {
    auto &v = f[e];
    if (!field)
        v += c;
    else
        v = extension ? extension->add(v.get_num(), c.get_num()) : field->residue(v + c);
    if (!v)
        f.erase(e);
}
Poly AffineRing::read(const std::string &source) const {
    if (source == "1")
        return one();
    if (source == "0")
        return {};
    const auto variable_name = std::find(names.begin(), names.end(), source);
    if (variable_name != names.end())
        return variable(variable_name - names.begin());
    return field ? parse(*field, names, source, extension.get()) : local::parse_expression(names, source);
}
Poly AffineRing::variable(size_t i) const {
    Powers e(names.size());
    e.at(i) = 1;
    return {{e, 1}};
}
Poly AffineRing::difference(Poly a, const Poly &b) const {
    for (const auto &[e, c] : b) {
        auto &v = a[e];
        v = subtract(v, c);
        if (!v)
            a.erase(e);
    }
    return a;
}
Poly AffineRing::multiply(const Poly &a, const Poly &b) const {
    Poly result;
    for (const auto &[i, c] : a)
        for (const auto &[j, d] : b) {
            auto e = i;
            for (size_t k = 0; k < j.size(); ++k)
                e[k] += j[k];
            accumulate(result, e, product(c, d));
        }
    return result;
}
Poly AffineRing::derivative(const Poly &f, size_t j) const {
    Poly d;
    for (const auto &[e, c] : f)
        if (e[j] != 0) {
            auto v = e;
            --v[j];
            auto scalar = product(c, field ? field->residue(e[j]) : mpq_class(e[j]));
            if (scalar)
                d.emplace(std::move(v), scalar);
        }
    return d;
}
Poly AffineRing::substitute(const Poly &f, const Basis &images) const {
    if (std::all_of(images.begin(), images.end(),
                    [](const Poly &g) { return g.size() == 1 && g.begin()->second == 1; })) {
        Poly result;
        for (const auto &[e, c] : f) {
            Powers term(names.size());
            for (size_t i = 0; i < images.size(); ++i)
                if (e[i] != 0) {
                    const auto &powers = images[i].begin()->first;
                    for (size_t j = 0; j < names.size(); ++j)
                        term[j] += e[i] * powers[j];
                }
            accumulate(result, term, c);
        }
        return result;
    }
    Names substitutions;
    for (const auto &image : images)
        substitutions.push_back("(" + text(image) + ")");
    if (extension) {
        substitutions.push_back(extension->name);
        return read(local::format_polynomial(extension->expand(f), substitutions));
    }
    return read(local::format_polynomial(f, substitutions));
}
// FLINT's naive Buchberger routine reads leading exponents into machine words.
// Keep sparse GMP powers throughout completion and interreduction for wide inputs.
Basis AffineRing::wide_finite_basis(const Basis &fs, bool lex) const {
    Basis basis;
    std::vector<Powers> heads;
    auto insert = [&](Poly f) {
        f = ordered_remainder(*this, std::move(f), basis, lex);
        if (f.empty())
            return false;
        heads.push_back(local::global_head(f, lex));
        const auto leading = f.at(heads.back());
        if (leading != 1)
            for (auto &[e, c] : f)
                c = divide(c, leading);
        basis.push_back(std::move(f));
        return basis.back() == one();
    };
    for (const auto &f : fs)
        if (insert(f))
            return {one()};
    for (size_t j = 1; j < basis.size(); ++j)
        for (size_t i = 0; i < j; ++i) {
            const auto &a = heads[i], &b = heads[j];
            Powers lcm(a.size());
            bool coprime = true;
            for (size_t v = 0; v < a.size(); ++v) {
                coprime &= a[v] == 0 || b[v] == 0;
                lcm[v] = std::max(a[v], b[v]);
            }
            if (coprime)
                continue;
            Poly pair;
            for (size_t index : {i, j}) {
                const auto &g = basis[index];
                const auto &head = heads[index];
                for (const auto &[powers, coefficient] : g) {
                    if (powers == head)
                        continue;
                    auto e = powers;
                    for (size_t v = 0; v < e.size(); ++v)
                        e[v] += lcm[v] - head[v];
                    accumulate(pair, e, index == i ? coefficient : subtract(0, coefficient));
                }
            }
            if (insert(std::move(pair)))
                return {one()};
        }
    Basis out;
    for (size_t i = 0; i < basis.size(); ++i) {
        const auto &head = heads[i];
        if (std::any_of(heads.begin(), heads.end(), [&](const Powers &other) {
                return &other != &head && local::monomial_divides(other, head);
            }))
            continue;
        Poly tail = basis[i];
        auto leading = tail.extract(head);
        tail = ordered_remainder(*this, std::move(tail), basis, lex);
        tail.insert(std::move(leading));
        out.push_back(std::move(tail));
    }
    std::sort(out.begin(), out.end());
    return out;
}
Basis AffineRing::basis(const Basis &fs) const {
    if (fs.empty())
        return {};
    if (fs.size() == 1) {
        auto g = fs.front();
        if (g.empty())
            return {};
        const auto leading = g.rbegin()->second;
        if (leading != 1)
            for (auto &[e, a] : g)
                a = divide(a, leading);
        return {std::move(g)};
    }
    if (!field) {
        auto result = primary::reduced(fs, names.size(), true);
        std::sort(result.begin(), result.end());
        return result;
    }
    if (extension) {
        bool prime_coefficients = true;
        for (const auto &f : fs) {
            if (f.size() == 1 && f.begin()->first == Powers(names.size()))
                return {one()};
            for (const auto &[e, c] : f)
                if (c >= field->modulus())
                    prime_coefficients = false;
        }
        if (!prime_coefficients || (names.size() <= 8 && fs.size() <= 8)) {
            if (auto direct = small_finite_basis(*this, fs))
                return std::move(*direct);
        }
        if (prime_coefficients)
            return AffineRing{field, names}.basis(fs);
        // With geometric variables before a, lifting a monic reduced K-basis
        // and adjoining m(a) gives the reduced F_p lex basis: its leading
        // monomials are unchanged and relatively prime to LM(m). Consequently
        // folding the computed basis back into K discards exactly the modulus.
        AffineRing expanded{field, names};
        expanded.names.push_back(extension->name);
        Basis generators;
        for (const auto &f : fs)
            generators.push_back(extension->expand(f));
        Poly modulus;
        Powers e(expanded.names.size());
        for (const auto &c : extension->modulus) {
            if (c != 0)
                modulus[e] = c;
            ++e.back();
        }
        generators.push_back(std::move(modulus));
        Basis out;
        for (const auto &g : expanded.basis(generators)) {
            auto row = extension->fold(g);
            if (!row.empty())
                out.push_back(std::move(row));
        }
        std::sort(out.begin(), out.end());
        return out;
    }
    if (names.size() >= 4 && names.size() <= 8 && fs.size() >= 3 && field->modulus() <= 251) {
        if (auto direct = small_finite_basis(*this, fs))
            return std::move(*direct);
    }
    Context c(*this);
    Vector input(c), gb(c), reduced(c);
    Element t(c);
    for (const auto &f : fs)
        if (!f.empty()) {
            if (f.size() == 1 && f.begin()->first == Powers(names.size()))
                return {one()};
            t.assign(f);
            if (t.v->bits >= FLINT_BITS)
                return wide_finite_basis(fs);
            fmpz_mod_mpoly_vec_append(input.v, t.v, c.ctx);
        }
    if (!input.v->length)
        return {};
    fmpz_mod_mpoly_buchberger_naive(gb.v, input.v, c.ctx);
    fmpz_mod_mpoly_vec_autoreduction_groebner(reduced.v, gb.v, c.ctx);
    Basis out;
    for (slong i = 0; i < reduced.v->length; ++i)
        out.push_back(extract(reduced.v->p + i, c));
    std::sort(out.begin(), out.end());
    return out;
}
Poly AffineRing::remainder(Poly f, const Basis &gb, Poly *quotient) const {
    if (gb.empty())
        return f;
    Poly out;
    while (!f.empty()) {
        auto lead = f.extract(std::prev(f.end()));
        const auto &e = lead.key();
        const auto reducer = std::find_if(gb.begin(), gb.end(), [&](const Poly &g) {
            return !g.empty() && local::monomial_divides(g.rbegin()->first, e);
        });
        if (reducer == gb.end()) {
            out.insert(out.begin(), std::move(lead));
            continue;
        }
        const auto &g = *reducer;
        const auto &[head, lc] = *g.rbegin();
        if (g.size() == 1 && !quotient)
            continue;
        Powers shift = e;
        for (size_t j = 0; j < shift.size(); ++j)
            shift[j] -= head[j];
        const auto factor = lc == 1 ? lead.mapped() : divide(lead.mapped(), lc);
        if (quotient)
            quotient->emplace(shift, factor);
        // The extracted leading term cancels exactly, including in an extension.
        for (auto term = std::next(g.rbegin()); term != g.rend(); ++term) {
            auto k = term->first;
            for (size_t j = 0; j < k.size(); ++j)
                k[j] += shift[j];
            auto pos = f.try_emplace(std::move(k)).first;
            pos->second = subtract(pos->second, product(factor, term->second));
            if (!pos->second)
                f.erase(pos);
        }
    }
    return out;
}
bool AffineRing::empty(const Basis &fs) const {
    const Powers origin(names.size());
    if (std::none_of(fs.begin(), fs.end(), [&](const Poly &f) { return f.count(origin); }))
        return false;
    if (extension) {
        Basis monomials;
        const Poly *residual = nullptr;
        for (const auto &g : fs) {
            if (g.size() == 1) {
                if (g.count(origin))
                    return true;
                monomials.push_back(g);
            } else if (g.size() > 1) {
                if (residual)
                    return basis(fs) == Basis{one()};
                residual = &g;
            }
        }
        // On each coordinate subspace cut out by the monomial radical, a
        // polynomial is a unit exactly when it restricts to a nonzero constant.
        if (residual && residual->count(origin)) {
            auto terms = *residual;
            terms.erase(origin);
            return radical_contains(monomials, terms);
        }
        return false;
    }
    return basis(fs) == Basis{one()};
}
AffineRing AffineRing::extend(const std::string &hint) const {
    Names extended = names;
    auto name = hint;
    while ((extension && extension->name == name) ||
           std::find(extended.begin(), extended.end(), name) != extended.end())
        name += "_";
    extended.insert(extended.begin(), name);
    return {field, extended, extension};
}
Poly lift(const Poly &f) {
    Poly out;
    for (const auto &[e, c] : f) {
        Powers v{0};
        v.insert(v.end(), e.begin(), e.end());
        out.emplace(std::move(v), c);
    }
    return out;
}
Basis lifted(const Basis &fs) {
    Basis out;
    for (const auto &f : fs)
        out.push_back(lift(f));
    return out;
}
bool AffineRing::radical_contains(const Basis &fs, const Poly &f) const {
    if (f.empty() || std::find(fs.begin(), fs.end(), f) != fs.end())
        return true;
    if (std::all_of(fs.begin(), fs.end(), [](const Poly &g) { return g.size() <= 1; })) {
        // The radical of a monomial ideal is generated by its squarefree supports.
        for (const auto &[term, c] : f) {
            bool divisible = false;
            for (const auto &g : fs)
                if (!g.empty()) {
                    const auto &generator = g.begin()->first;
                    bool contains = true;
                    for (size_t j = 0; j < term.size(); ++j)
                        if (generator[j] != 0 && term[j] == 0) {
                            contains = false;
                            break;
                        }
                    if (contains) {
                        divisible = true;
                        break;
                    }
                }
            if (!divisible)
                return false;
        }
        return true;
    }
    // A nonmonomial principal generator cannot divide any power of a monomial.
    if (fs.size() == 1 && fs.front().size() > 1 && f.size() == 1)
        return false;
    auto ext = extend("inv");
    auto eq = lifted(fs);
    eq.push_back(ext.difference(ext.multiply(ext.variable(0), lift(f)), ext.one()));
    return ext.empty(eq);
}
namespace {
// Contract an elimination basis across the extra, lexicographically first variable.
Basis contract(const Basis &gb) {
    Basis out;
    for (const auto &g : gb)
        if (g.rbegin()->first.front() == 0) {
            Poly row;
            for (const auto &[e, c] : g)
                row.emplace(Powers(e.begin() + 1, e.end()), c);
            out.push_back(std::move(row));
        }
    return out;
}
} // namespace
Basis AffineRing::intersect(const Basis &a, const Basis &b) const {
    if (a.empty() || b.empty())
        return {};
    auto ext = extend("selector");
    auto t = ext.variable(0);
    auto u = ext.difference(ext.one(), t);
    Basis equations;
    for (const auto &g : a)
        equations.push_back(ext.multiply(t, lift(g)));
    for (const auto &g : b)
        equations.push_back(ext.multiply(u, lift(g)));
    return contract(ext.basis(equations));
}
bool AffineRing::dense_complement(const Basis &ideal, const Basis &centre) const {
    Basis closure{one()};
    for (const auto &g : centre) {
        auto part = saturate(ideal, g);
        if (part == ideal)
            return true;
        closure = closure == Basis{one()} ? part : intersect(closure, part);
        if (closure == ideal)
            return true;
    }
    return closure == ideal;
}
Basis AffineRing::saturate(const Basis &fs, const Poly &by) const {
    if (by == one())
        return basis(fs);
    if (by.size() == 1) {
        const auto &pivot = by.begin()->first;
        Basis stripped;
        // These coordinate factors are units after inverting the pivot.
        for (const auto &f : fs) {
            if (f.empty())
                continue;
            auto common = f.begin()->first;
            for (size_t j = 0; j < pivot.size(); ++j) {
                if (pivot[j] == 0)
                    common[j] = 0;
                else
                    for (const auto &[e, c] : f)
                        common[j] = std::min(common[j], e[j]);
            }
            Poly divided;
            for (const auto &[e, c] : f) {
                auto term = e;
                for (size_t j = 0; j < term.size(); ++j)
                    term[j] -= common[j];
                divided.emplace(std::move(term), c);
            }
            stripped.push_back(std::move(divided));
        }
        auto gb = basis(stripped);
        // If the pivot preserves standard monomials, multiplication by it
        // is injective in the quotient. The stripped ideal is then saturated.
        if (std::all_of(gb.begin(), gb.end(), [&](const Poly &g) {
                for (size_t j = 0; j < pivot.size(); ++j)
                    if (pivot[j] != 0 && g.rbegin()->first[j] != 0)
                        return false;
                return true;
            }))
            return gb;
    }
    auto ext = extend("inv");
    auto eq = lifted(fs);
    eq.push_back(ext.difference(ext.multiply(ext.variable(0), lift(by)), ext.one()));
    return contract(ext.basis(eq));
}
std::optional<Poly> AffineRing::quotient(const Basis &relations, const Poly &total, const Poly &by) const {
    if (relations.empty() && !by.empty()) {
        Poly q;
        if (remainder(total, {by}, &q).empty())
            return q;
        return {};
    }
    auto ext = extend("div");
    auto eq = lifted(relations);
    auto inv = ext.variable(0);
    eq.push_back(ext.difference(ext.multiply(inv, lift(by)), ext.one()));
    auto value = ext.remainder(ext.multiply(inv, lift(total)), ext.basis(eq));
    Poly result;
    for (const auto &[e, c] : value) {
        if (e[0] != 0)
            return {};
        result.emplace(Powers(e.begin() + 1, e.end()), c);
    }
    return result;
}
bool AffineRing::squarefree(const Poly &f) const {
    auto jacobian_squarefree = [&] {
        // A repeated factor gives a codimension-one component of the
        // Jacobian locus. The initial ideal has the same dimension, and
        // its height-one monomial primes are generated by single variables.
        Basis jacobian{f};
        for (size_t j = 0; j < names.size(); ++j)
            jacobian.push_back(derivative(f, j));
        auto gb = basis(jacobian);
        for (size_t j = 0; j < names.size(); ++j)
            if (std::all_of(gb.begin(), gb.end(),
                            [&](const Poly &row) { return row.rbegin()->first[j] > 0; }))
                return false;
        return true;
    };
    if (!field || extension)
        return jacobian_squarefree();
    Context c(*this);
    Element g(c), deriv(c), result(c), source(c);
    source.assign(f);
    fmpz_mod_mpoly_set(g.v, source.v, c.ctx);
    for (size_t i = 0; i < names.size(); ++i) {
        fmpz_mod_mpoly_derivative(deriv.v, source.v, i, c.ctx);
        if (!fmpz_mod_mpoly_gcd(result.v, g.v, deriv.v, c.ctx)) {
            return jacobian_squarefree();
        }
        if (fmpz_mod_mpoly_is_one(result.v, c.ctx))
            return true;
        fmpz_mod_mpoly_swap(g.v, result.v, c.ctx);
    }
    return false;
}
std::optional<std::vector<std::pair<Poly, mpz_class>>> extension_factors(const AffineRing &, const Poly &);
std::optional<std::vector<std::pair<Poly, mpz_class>>> AffineRing::factors(const Poly &f) const {
    if (!field)
        return primary::factors(f, names.size());
    if (extension)
        return extension_factors(*this, f);
    Context c(*this);
    Element a(c);
    a.assign(f);
    fmpz_mod_mpoly_factor_t fac;
    fmpz_mod_mpoly_factor_init(fac, c.ctx);
    const bool ok = fmpz_mod_mpoly_factor(fac, a.v, c.ctx);
    std::vector<std::pair<Poly, mpz_class>> out;
    if (ok)
        for (slong i = 0; i < fac->num; ++i) {
            mpz_class exp;
            fmpz_get_mpz(exp.get_mpz_t(), fac->exp + i);
            out.emplace_back(extract(fac->poly + i, c), exp);
        }
    fmpz_mod_mpoly_factor_clear(fac, c.ctx);
    if (!ok)
        return {};
    return out;
}
} // namespace atlas::prime
