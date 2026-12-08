// Explicit coordinate changes between ordinary affine charts. Each chart map
// is a polynomial map of affine n-space. Its inverse is computed once by
// elimination and certified by substitution; a transition between two charts
// is then a composition of polynomials followed by gcd reductions in FLINT.
// gr.h declares its multivariate rings only after mpoly.h.
#include <flint/mpoly.h>
#include "chart_transition.hpp"
#include "flint_polynomial.hpp"
#include "sparse_flint.hpp"
#include <algorithm>
#include <cmath>
#include <flint/fmpq_mpoly.h>
#include <flint/gr.h>
#include <flint/gr_mat.h>
#include <map>

namespace atlas::transition {
namespace {
using local::Powers;
using local::SparseFlintRing;

struct Values {
    std::vector<PolyValue> items;
    std::vector<fmpq_mpoly_struct *> pointers;
    Values(const Basis &rows, SparseFlintRing &ring) {
        items.reserve(rows.size());
        for (const auto &f : rows) {
            items.emplace_back(ring.ctx);
            ring.write(items.back().p, f);
        }
        for (auto &item : items)
            pointers.push_back(item.p);
    }
};

// Charts can carry wide exponents. A power of a monomial stays one term,
// but a composition can have as many terms as the products of powers of the
// image terms allow, at most the number of monomials of its degree in the
// target ring. Decline when both counts exceed 2^24 terms; the closed
// overlap then decides the pair, as before.
constexpr double TERM_LIMIT = 24 * 0.6931471805599453;
double log_binomial(double top, double k) {
    return std::lgamma(top + 1) - std::lgamma(k + 1) - std::lgamma(top - k + 1);
}
// Bound the terms of the product of the powers image_j^e_j, n target variables.
double log_terms(const std::vector<mpz_class> &exponents, const std::vector<slong> &lengths,
                 const std::vector<mpz_class> &degrees, slong n) {
    double products = 0;
    mpz_class total = 0;
    for (size_t j = 0; j < exponents.size(); ++j) {
        if (exponents[j] == 0 || lengths[j] <= 1)
            continue;
        if (!exponents[j].fits_slong_p())
            products = INFINITY;
        else
            products += log_binomial(exponents[j].get_d() + double(lengths[j] - 1), double(lengths[j] - 1));
        total += exponents[j] * degrees[j];
    }
    if (products == 0)
        return 0;
    const double bound = total.get_d() < 1e15 ? log_binomial(total.get_d() + double(n), double(n)) : INFINITY;
    return std::min(products, bound);
}
mpz_class total_degree(const fmpq_mpoly_t f, const fmpq_mpoly_ctx_t ctx) {
    Z degree;
    fmpq_mpoly_total_degree_fmpz(&degree.v, f, ctx);
    mpz_class out;
    fmpz_get_mpz(out.get_mpz_t(), &degree.v);
    return out;
}
void compose_into(fmpq_mpoly_t out, const fmpq_mpoly_t f, fmpq_mpoly_struct *const *images,
                  const fmpq_mpoly_ctx_t from, const fmpq_mpoly_ctx_t to) {
    const slong n = fmpq_mpoly_ctx_nvars(from);
    std::vector<Z> degrees(n);
    std::vector<fmpz *> entries;
    for (auto &d : degrees)
        entries.push_back(&d.v);
    fmpq_mpoly_degrees_fmpz(entries.data(), f, from);
    std::vector<mpz_class> exponents(n), image_degrees(n);
    std::vector<slong> lengths(n);
    // The target variables that occur in the images used, and a bound for
    // the total degree of every term of the composition.
    const slong targets = fmpq_mpoly_ctx_nvars(to);
    std::vector<bool> occurs(targets);
    std::vector<Z> image_powers(targets);
    std::vector<fmpz *> image_entries;
    for (auto &d : image_powers)
        image_entries.push_back(&d.v);
    mpz_class whole = 0;
    for (slong j = 0; j < n; ++j) {
        fmpz_get_mpz(exponents[j].get_mpz_t(), &degrees[j].v);
        lengths[j] = fmpq_mpoly_length(images[j], to);
        if (lengths[j] > 1)
            image_degrees[j] = total_degree(images[j], to);
        if (exponents[j] == 0)
            continue;
        whole += exponents[j] * total_degree(images[j], to);
        fmpq_mpoly_degrees_fmpz(image_entries.data(), images[j], to);
        for (slong k = 0; k < targets; ++k)
            occurs[k] = occurs[k] || fmpz_sgn(image_entries[k]) > 0;
    }
    // Each term of f contributes at most one such product, and all terms of
    // the result are monomials of degree at most `whole` in the variables
    // that occur.
    const double growth = log_terms(exponents, lengths, image_degrees, targets);
    const double used = double(std::count(occurs.begin(), occurs.end(), true));
    const double union_bound = whole.get_d() < 1e15 ? log_binomial(whole.get_d() + used, used) : INFINITY;
    if (growth > 0 &&
        std::min(growth + std::log(double(std::max<slong>(1, fmpq_mpoly_length(f, from)))), union_bound) > TERM_LIMIT)
        throw Limit("A chart composition would have too many terms.");
    if (!fmpq_mpoly_compose_fmpq_mpoly(out, f, images, from, to))
        throw Limit("A chart composition exceeds FLINT's limits.");
}

// Divide by the gcd and make the denominator lex-monic.
void reduce(fmpq_mpoly_t n, fmpq_mpoly_t d, const fmpq_mpoly_ctx_t ctx) {
    PolyValue g(ctx), a(ctx), b(ctx);
    if (!fmpq_mpoly_gcd_cofactors(g.p, a.p, b.p, n, d, ctx))
        throw Limit("A chart transition could not be reduced.");
    fmpq_t lead;
    fmpq_init(lead);
    fmpq_mpoly_get_term_coeff_fmpq(lead, b.p, 0, ctx);
    fmpq_mpoly_scalar_div_fmpq(n, a.p, lead, ctx);
    fmpq_mpoly_scalar_div_fmpq(d, b.p, lead, ctx);
    fmpq_clear(lead);
}

// The relation D(x)u_k - N(x) generating the elimination ideal of the graph
// (F_i(u) - x_i) in Q[u_k, x]. A lexicographic basis with the other chart
// coordinates first and u_k next contains it when F is birational.
std::optional<std::pair<Polynomial, Polynomial>> eliminate(const Basis &map, size_t n, size_t k) {
    const size_t width = 2 * n;
    Basis rows;
    for (size_t i = 0; i < n; ++i) {
        Polynomial row;
        for (const auto &[e, c] : map[i]) {
            Powers p(width);
            for (size_t j = 0; j < n; ++j)
                p[j == k ? n - 1 : (j < k ? j : j - 1)] = e[j];
            row.emplace(std::move(p), c);
        }
        Powers x(width);
        x[n + i] = 1;
        row[x] -= 1;
        if (row[x] == 0)
            row.erase(x);
        rows.push_back(std::move(row));
    }
    for (const auto &f : primary::reduced(rows, width, true)) {
        const auto &head = f.rbegin()->first;
        if (std::any_of(head.begin(), head.begin() + (n - 1), [](const auto &e) { return e != 0; }) ||
            head[n - 1] != 1)
            continue;
        Polynomial numerator, denominator;
        for (const auto &[e, c] : f) {
            Powers x(e.begin() + n, e.end());
            if (e[n - 1] == 1)
                denominator.emplace(std::move(x), c);
            else
                numerator.emplace(std::move(x), -c);
        }
        return std::pair{std::move(numerator), std::move(denominator)};
    }
    return std::nullopt;
}

std::optional<Fractions> compute_inverse(const Basis &map, size_t n) {
    if (!n || map.size() != n)
        return std::nullopt;
    SparseFlintRing chart(n), base(n);
    Fractions result;
    for (size_t k = 0; k < n; ++k) {
        Powers unit(n);
        unit[k] = 1;
        const Polynomial coordinate{{unit, 1}};
        auto known = std::find(map.begin(), map.end(), coordinate);
        if (known != map.end()) {
            Powers x(n);
            x[known - map.begin()] = 1;
            result.emplace_back(Polynomial{{x, 1}}, Polynomial{{Powers(n), 1}});
            continue;
        }
        auto relation = eliminate(map, n, k);
        if (!relation || relation->second.empty())
            return std::nullopt;
        PolyValue a(base.ctx), b(base.ctx);
        base.write(a.p, relation->first);
        base.write(b.p, relation->second);
        reduce(a.p, b.p, base.ctx);
        result.emplace_back(base.read(a.p), base.read(b.p));
    }
    // G(F(u)) = u: each composed denominator is nonzero and clears u_k.
    const Values images(map, chart);
    for (size_t k = 0; k < n; ++k) {
        PolyValue a(chart.ctx), b(chart.ctx), u(chart.ctx);
        base.write(u.p, result[k].first);
        compose_into(a.p, u.p, images.pointers.data(), base.ctx, chart.ctx);
        base.write(u.p, result[k].second);
        compose_into(b.p, u.p, images.pointers.data(), base.ctx, chart.ctx);
        if (fmpq_mpoly_is_zero(b.p, chart.ctx))
            return std::nullopt;
        fmpq_mpoly_gen(u.p, k, chart.ctx);
        fmpq_mpoly_mul(b.p, b.p, u.p, chart.ctx);
        if (!fmpq_mpoly_equal(a.p, b.p, chart.ctx))
            return std::nullopt;
    }
    // Hence F is generically injective, so its image has dimension n and F
    // is dominant, hence birational with inverse G. Then F(G(F(u))) = F(u)
    // with F dominant gives F(G(x)) = x as well, without a further
    // composition, which over the lcm of the denominators can be large.
    return result;
}
} // namespace

namespace {
// Charts of one atlas are compared many times; the inverse is per chart.
thread_local std::map<std::pair<size_t, Basis>, std::optional<Fractions>> cache;
} // namespace

void forget() { cache.clear(); }

std::optional<Fractions> inverse(const Basis &map, size_t width) {
    auto key = std::pair{width, map};
    auto found = cache.find(key);
    if (found != cache.end())
        return found->second;
    std::optional<Fractions> value;
    try {
        value = compute_inverse(map, width);
    } catch (const Expired &) {
        throw;
    } catch (const std::exception &) {
        // Out of range for the exact kernels: callers use the general route.
        value.reset();
    }
    if (cache.size() >= 4096)
        cache.clear();
    cache.emplace(std::move(key), value);
    return value;
}

namespace {
// Every prime factor of the Jacobian determinant divides the product of the
// pivots: repeatedly divide the determinant by its gcd with that product.
bool etale_off(const Basis &map, size_t width, const Basis &pivots) {
    SparseFlintRing chart(width);
    const Values images(map, chart);
    PolyValue jacobian(chart.ctx), product(chart.ctx), g(chart.ctx), q(chart.ctx);
    gr_ctx_t ring;
    gr_ctx_init_fmpq_mpoly(ring, width, ORD_LEX);
    gr_mat_t matrix;
    gr_mat_init(matrix, width, width, ring);
    for (size_t i = 0; i < width; ++i)
        for (size_t j = 0; j < width; ++j)
            fmpq_mpoly_derivative(static_cast<fmpq_mpoly_struct *>(gr_mat_entry_ptr(matrix, i, j, ring)),
                                  images.pointers[i], j, chart.ctx);
    const int status = gr_mat_det(jacobian.p, matrix, ring);
    gr_mat_clear(matrix, ring);
    gr_ctx_clear(ring);
    if (status != GR_SUCCESS)
        throw Limit("The Jacobian determinant could not be computed.");
    if (fmpq_mpoly_is_zero(jacobian.p, chart.ctx))
        return false;
    fmpq_mpoly_one(product.p, chart.ctx);
    for (const auto &pivot : pivots) {
        chart.write(q.p, pivot);
        fmpq_mpoly_mul(product.p, product.p, q.p, chart.ctx);
    }
    while (!fmpq_mpoly_is_fmpq(jacobian.p, chart.ctx)) {
        if (!fmpq_mpoly_gcd(g.p, jacobian.p, product.p, chart.ctx))
            throw Limit("A Jacobian gcd could not be computed.");
        if (fmpq_mpoly_is_fmpq(g.p, chart.ctx))
            return false;
        if (!fmpq_mpoly_divides(q.p, jacobian.p, g.p, chart.ctx))
            throw std::logic_error("A gcd does not divide its argument.");
        fmpq_mpoly_swap(jacobian.p, q.p, chart.ctx);
    }
    return true;
}
} // namespace

bool open_immersion(const Basis &map, size_t width, const Basis &pivots) {
    if (!inverse(map, width))
        return false;
    try {
        return etale_off(map, width, pivots);
    } catch (const Expired &) {
        throw;
    } catch (const std::exception &) {
        return false;
    }
}

std::optional<Fractions> compose(const Fractions &inverse, const Basis &map, size_t width) {
    if (!width || map.empty())
        return std::nullopt;
    SparseFlintRing chart(width), base(map.size());
    const Values images(map, chart);
    Fractions result;
    PolyValue a(chart.ctx), b(chart.ctx), f(base.ctx);
    for (const auto &[numerator, denominator] : inverse) {
        base.write(f.p, numerator);
        compose_into(a.p, f.p, images.pointers.data(), base.ctx, chart.ctx);
        base.write(f.p, denominator);
        compose_into(b.p, f.p, images.pointers.data(), base.ctx, chart.ctx);
        if (fmpq_mpoly_is_zero(b.p, chart.ctx))
            return std::nullopt;
        reduce(a.p, b.p, chart.ctx);
        result.emplace_back(chart.read(a.p), chart.read(b.p));
    }
    return result;
}
} // namespace atlas::transition
