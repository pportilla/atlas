// Certified reduced lexicographic bases via a univariate representation.
#include "chow_basis.hpp"
#include "chow_projection.hpp"
#include "f4_trace.hpp"

namespace atlas {
using namespace finite_quotient;
using namespace chow;
namespace {
constexpr unsigned max_projection_primes = 160;

// Bound every coefficient of Res(F_1,...,F_n, t z - x_n - s x_i)
// on the unit torus in t,s. Full simplex supports give the classical
// projective resultant, including after specializing coefficients to zero.
bool chow_bound(const std::vector<Poly>& forms, size_t dimension, Z& bound) {
    Z norm, power;
    fmpz_set_ui(&bound.v, 3);
    fmpz_pow_ui(&bound.v, &bound.v, dimension);
    for (const Poly& g : forms) {
        fmpz_zero(&norm.v);
        for (const Z& c : g.c) {
            if (fmpz_sgn(&c.v) >= 0)
                fmpz_add(&norm.v, &norm.v, &c.v);
            else
                fmpz_sub(&norm.v, &norm.v, &c.v);
        }
        const ulong exponent = dimension / g.m[0];
        // The entire CRT budget cannot exceed this many bits.
        if (fmpz_bits(&norm.v) - 1 > 31 * max_projection_primes / exponent) return false;
        fmpz_pow_ui(&power.v, &norm.v, exponent);
        fmpz_mul(&bound.v, &bound.v, &power.v);
        if (fmpz_bits(&bound.v) > 31 * max_projection_primes) return false;
    }
    return true;
}

bool uniquely_lifted(const std::vector<IntPoly>& tuple, const Z& bound, const Z& modulus) {
    Z height, maximum;
    for (const auto& f : tuple) {
        fmpz_poly_height(&height.v, f.p);
        if (fmpz_cmp(&height.v, &maximum.v) > 0) fmpz_set(&maximum.v, &height.v);
    }
    fmpz_add(&maximum.v, &maximum.v, fmpz_poly_lead(tuple[0].p));
    fmpz_mul(&maximum.v, &maximum.v, &bound.v);
    return fmpz_cmp(&modulus.v, &maximum.v) > 0;
}

void append_term(Poly& polynomial, const Ring& lex, long* exponents, const fmpz* coefficient, bool negate) {
    if (fmpz_is_zero(coefficient)) return;
    const size_t start = polynomial.m.size();
    polynomial.m.resize(start + lex.stride);
    lex.pack(polynomial.m.data() + start, exponents);
    auto& c = polynomial.c.emplace_back();
    if (negate)
        fmpz_neg(&c.v, coefficient);
    else
        fmpz_set(&c.v, coefficient);
}

bool expand_shape(const Ring& lex, const std::vector<IntPoly>& tuple, Engine& result) {
    IntPoly h, derivative;
    fmpz_poly_primitive_part(h.p, tuple[0].p);
    fmpz_poly_derivative(derivative.p, tuple[0].p);
    const long d = fmpz_poly_degree(h.p);
    auto norm_bits = [](const fmpz_poly_t f) {
        if (!f->length) return size_t{0};
        return static_cast<size_t>(std::abs(fmpz_poly_max_bits(f))) + (FLINT_BIT_COUNT(f->length) + 1) / 2;
    };
    const size_t h_bits = norm_bits(h.p), derivative_bits = norm_bits(derivative.p);
    size_t rhs_bits = 0;
    for (int i = 1; i < lex.n; ++i) rhs_bits = std::max(rhs_bits, norm_bits(tuple[i].p));
    // A H' + B H = U is a Sylvester system. Its determinant times
    // every coefficient of A is an integer; Hadamard bounds each replaced
    // column by the norm of U and leaves the other columns unchanged.
    const size_t bits = 2 + (d - 1) * h_bits + d * derivative_bits +
                        std::max(rhs_bits, std::min(h_bits, derivative_bits)) - std::min(h_bits, derivative_bits);
    constexpr ulong prime_bits = FLINT_BITS - 3;
    const size_t count = (bits + prime_bits - 1) / prime_bits;
    const size_t width = 1 + (lex.n - 1) * d;
    if (count > (1U << 23) / width) return false;
    std::vector<ulong> primes;
    std::vector<ulong> images(count * width);
    ulong p = UWORD(1) << prime_bits;
    while (primes.size() < count) {
        check_deadline();
        p = n_nextprime(p, 1);
        ModPoly hp(p), dh(p), inverse(p), rhs(p), answer(p);
        fmpz_poly_get_nmod_poly(hp.p, h.p);
        fmpz_poly_get_nmod_poly(dh.p, derivative.p);
        if (nmod_poly_degree(hp.p) != d || nmod_poly_degree(dh.p) != d - 1) continue;
        const ulong det = nmod_poly_resultant(hp.p, dh.p);
        if (!det) continue;
        nmod_poly_invmod(inverse.p, dh.p, hp.p);
        nmod_poly_scalar_mul_nmod(inverse.p, inverse.p, det);
        size_t k = primes.size();
        images[k] = det;
        for (int v = 1; v < lex.n; ++v) {
            fmpz_poly_get_nmod_poly(rhs.p, tuple[v].p);
            nmod_poly_mulmod(answer.p, rhs.p, inverse.p, hp.p);
            for (long j = 0; j < d; ++j) {
                k += count;
                images[k] = nmod_poly_get_coeff_ui(answer.p, j);
            }
        }
        primes.push_back(p);
    }
    struct Products {
        fmpz_comb_t tree;
        fmpz_comb_temp_t temp;
        explicit Products(const std::vector<ulong>& p) {
            fmpz_comb_init(tree, p.data(), p.size());
            fmpz_comb_temp_init(temp, tree);
        }
        ~Products() {
            fmpz_comb_temp_clear(temp);
            fmpz_comb_clear(tree);
        }
    } products(primes);
    Z det, coefficient;
    fmpz_multi_CRT_ui(&det.v, images.data(), products.tree, products.temp, 1);
    std::vector<Poly> basis(lex.n);
    long e[MAX_VARIABLES]{};
    for (int i = 0; i < lex.n - 1; ++i) {
        check_deadline();
        e[i] = 1;
        append_term(basis[i], lex, e, &det.v, false);
        e[i] = 0;
        for (long j = d; j-- > 0;) {
            e[lex.n - 1] = j;
            fmpz_multi_CRT_ui(&coefficient.v, images.data() + (1 + i * d + j) * count, products.tree, products.temp, 1);
            append_term(basis[i], lex, e, &coefficient.v, true);
        }
        e[lex.n - 1] = 0;
    }
    for (long j = h.p->length; j-- > 0;) {
        e[lex.n - 1] = j;
        append_term(basis.back(), lex, e, h.p->coeffs + j, false);
    }
    result.R = lex;
    result.compute(basis, basis.size());
    return true;
}
} // namespace

bool shape_basis(const Ring& lex, const std::vector<Poly>& input, Engine& result) {
    if (!lex.lex || lex.graded || lex.coefficient_last || lex.n < 2 || lex.n >= MAX_VARIABLES) return false;
    Ring h, affine;
    h.init(lex.n + 1, 0, true);
    affine.init(lex.n, 0);
    std::vector<Poly> forms;
    for (const Poly& f : input) {
        if (f.empty()) continue;
        if (!f.m[0]) return false;
        // Bound the cost of a speculative trace before polynomial expansion.
        for (size_t j = 0; j < f.size(); ++j)
            if (f.m[j * lex.stride] > 256) return false;
        forms.push_back(homogenize(lex, h, f));
    }
    if (forms.size() < static_cast<size_t>(lex.n)) return false;
    F4Trace trace;
    const ulong initial = 2147483629;
    if (!trace.trace(h, forms, initial, 1U << 18, 1)) return false;
    std::vector<Poly> polynomials(trace.output_lengths.size());
    std::vector<const Poly*> pointers;
    for (size_t k = 0; k < polynomials.size(); ++k) {
        auto& f = polynomials[k];
        if (!affine_support(h, affine, trace.output_monomials[k], f)) return false;
        pointers.push_back(&f);
    }
    Staircase q;
    if (q.build(affine, pointers, 256) != Staircase::FINITE) return false;
    const int d = q.size();
    size_t bezout = 1;
    for (const Poly& g : forms) {
        if (g.m[0] > static_cast<size_t>(d) / bezout) {
            bezout = 0;
            break;
        }
        bezout *= g.m[0];
    }
    const bool full_degree = forms.size() == static_cast<size_t>(lex.n) && bezout == static_cast<size_t>(d);
    Z bound;
    if (full_degree && !chow_bound(forms, d, bound)) return false;
    Z modulus;
    fmpz_one(&modulus.v);
    std::vector<Z> residues(static_cast<size_t>(lex.n) * d);
    std::vector<uint32_t> coefficients;
    std::vector<ulong> values;
    ulong p = initial;
    unsigned good = 0;
    for (unsigned attempt = 0; attempt < max_projection_primes; ++attempt) {
        check_deadline();
        if (!attempt)
            coefficients = trace.output_residues;
        else {
            do {
                --p;
            } while (!n_is_prime(p));
            if (!trace.replay(forms, p, coefficients, 1)) continue;
        }
        size_t k = 0;
        for (auto& f : polynomials)
            for (Z& c : f.c) fmpz_set_ui(&c.v, coefficients[k++]);
        nmod_t mod;
        nmod_init(&mod, p);
        if (!project_basis(q, pointers, p, values, true)) {
            if (!good) return false;
            continue;
        }
        const ulong inverse = n_invmod(fmpz_fdiv_ui(&modulus.v, p), p);
        for (size_t j = 0; j < values.size(); ++j) {
            const ulong delta = nmod_sub(values[j], fmpz_fdiv_ui(&residues[j].v, p), mod);
            fmpz_addmul_ui(&residues[j].v, &modulus.v, nmod_mul(delta, inverse, mod));
        }
        fmpz_mul_ui(&modulus.v, &modulus.v, p);
        ++good;
        if (full_degree && fmpz_cmp(&modulus.v, &bound.v) <= 0) continue;
        if (good < 2 || (good > 4 && good % 4)) continue;
        std::vector<IntPoly> tuple(lex.n);
        if (!reconstruct(residues, modulus, d, tuple)) continue;
        if (full_degree ? uniquely_lifted(tuple, bound, modulus) : vanishes(h, forms, tuple))
            return expand_shape(lex, tuple, result);
    }
    return false;
}
} // namespace atlas
