// Factor proposals for the resolution search in the actual coefficient field.
// Each proposed divisor and order is independently checked in its Rees chart.
#include "prime_ideals.hpp"
#include "flint_polynomial.hpp"
#include <flint/nmod_poly.h>
#include <flint/fq_nmod.h>
#include <flint/fq_nmod_mpoly_factor.h>

namespace atlas::prime {
std::optional<std::vector<std::pair<Poly, mpz_class>>> extension_factors(const AffineRing &r, const Poly &f) {
    const auto &k = *r.extension;
    if (f.empty())
        return {};
    // Strip the coordinate factors first. A binomial with primitive exponent
    // difference becomes linear after an integral Laurent coordinate change.
    // Once its monomial content is removed it stays irreducible in K[x].
    auto minimum = f.begin()->first;
    for (const auto &[e, c] : f)
        for (size_t j = 0; j < e.size(); ++j)
            minimum[j] = std::min(minimum[j], e[j]);
    std::vector<std::pair<Poly, mpz_class>> out;
    for (size_t j = 0; j < minimum.size(); ++j)
        if (minimum[j])
            out.emplace_back(r.variable(j), minimum[j]);
    Poly residual;
    for (const auto &[e, c] : f) {
        auto v = e;
        for (size_t j = 0; j < v.size(); ++j)
            v[j] -= minimum[j];
        residual.emplace(v, r.divide(c, f.rbegin()->second));
    }
    if (residual == r.one())
        return out;
    mpz_class stride = 0;
    if (residual.size() == 2) {
        const auto &u = residual.begin()->first, &v = residual.rbegin()->first;
        for (size_t j = 0; j < u.size(); ++j) {
            mpz_class delta = u[j] - v[j];
            mpz_gcd(stride.get_mpz_t(), stride.get_mpz_t(), delta.get_mpz_t());
        }
    }
    if (stride == 1 || !k.p.fits_ulong_p()) {
        // For large characteristic the residual itself is a witness proposal.
        out.emplace_back(std::move(residual), 1);
        std::sort(out.begin(), out.end());
        return out;
    }
    const auto p = k.p.get_ui();
    nmod_poly_t modulus;
    nmod_poly_init(modulus, p);
    for (size_t j = 0; j < k.modulus.size(); ++j)
        nmod_poly_set_coeff_ui(modulus, j, k.modulus[j].get_ui());
    fq_nmod_ctx_t field;
    fq_nmod_ctx_init_modulus(field, modulus, k.name.c_str());
    fq_nmod_mpoly_ctx_t ctx;
    fq_nmod_mpoly_ctx_init(ctx, r.names.size(), ORD_LEX, field);
    fq_nmod_mpoly_t value;
    fq_nmod_mpoly_init(value, ctx);
    fq_nmod_t scalar;
    fq_nmod_init(scalar, field);
    Exponents exponents(r.names.size());
    for (const auto &[e, c] : residual) {
        nmod_poly_zero(scalar);
        mpz_class code = c.get_num();
        for (size_t j = 0; code; ++j, code /= p)
            nmod_poly_set_coeff_ui(scalar, j, mpz_fdiv_ui(code.get_mpz_t(), p));
        for (size_t j = 0; j < e.size(); ++j)
            fmpz_set_mpz(exponents.entries[j], e[j].get_mpz_t());
        fq_nmod_mpoly_set_coeff_fq_nmod_fmpz(value, scalar, exponents.entries.data(), ctx);
    }
    fq_nmod_mpoly_factor_t factors;
    fq_nmod_mpoly_factor_init(factors, ctx);
    bool ok = fq_nmod_mpoly_factor(factors, value, ctx);
    for (slong i = 0; ok && i < factors->num; ++i) {
        const auto g = factors->poly + i;
        Poly row;
        for (slong t = 0; t < g->length; ++t) {
            fq_nmod_mpoly_get_term_coeff_fq_nmod(scalar, g, t, ctx);
            mpz_class code = 0;
            for (slong j = scalar->length; j-- > 0;)
                code = code * p + nmod_poly_get_coeff_ui(scalar, j);
            fq_nmod_mpoly_get_term_exp_fmpz(exponents.entries.data(), g, t, ctx);
            Powers term(r.names.size());
            for (size_t j = 0; j < term.size(); ++j)
                fmpz_get_mpz(term[j].get_mpz_t(), exponents.entries[j]);
            row.emplace(std::move(term), code);
        }
        mpz_class order;
        fmpz_get_mpz(order.get_mpz_t(), factors->exp + i);
        out.emplace_back(std::move(row), order);
    }
    fq_nmod_mpoly_factor_clear(factors, ctx);
    fq_nmod_clear(scalar, field);
    fq_nmod_mpoly_clear(value, ctx);
    fq_nmod_mpoly_ctx_clear(ctx);
    fq_nmod_ctx_clear(field);
    nmod_poly_clear(modulus);
    if (!ok)
        return {};
    std::sort(out.begin(), out.end());
    return out;
}
} // namespace atlas::prime
