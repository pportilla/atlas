// Layer L4 of native/DEVICE.md: resultants as batches of determinants.
//
// Write f = c_f F and g = c_g G with F, G in Z[x] and m = deg_v F, n = deg_v G.
// Then Res_v(f, g) = c_f^n c_g^m Res_v(F, G), and Res_v(F, G) is the
// determinant of the (m + n) x (m + n) Sylvester matrix whose entries are the
// coefficients of v^j in F and G, polynomials in the other variables W.
//
// 1. Degrees. Each term of the determinant takes n rows of F and m rows of G,
//    so deg_w Res <= n deg_w F + m deg_w G =: d_w for every w in W.
// 2. Size. With the 1-norm of polynomials, |det| <= prod_rows sum_cols |entry|_1
//    gives ||Res||_inf <= ||F||_1^n ||G||_1^m =: B. Primes are taken until their
//    product exceeds 2B, so symmetric residues are the integer coefficients.
// 3. Images. Modulo each prime p, the Sylvester matrices at all points of the
//    grid prod_w {0, ..., d_w} form one batch of determinants on the device.
//    Determinants commute with evaluation and reduction, also where leading
//    coefficients vanish, because the matrix keeps the formal degrees.
// 4. Interpolation. The values on the grid determine the coefficients of
//    degree <= d_w by one inverse Vandermonde product per variable.
//
// Each step is exact, so no verification follows. The host polynomial
// resultant of FLINT is the twin of this route (native/affine.cpp).
#include "device_resultant.hpp"

#include "device_matrix.hpp"
#include "device_runtime.hpp"

#include <flint/fmpz_mpoly.h>
#include <flint/nmod.h>
#include <flint/nmod_mat.h>
#include <flint/ulong_extras.h>

#include <algorithm>
#include <chrono>
#include <sstream>
#include <vector>

namespace atlas::device_algebra {
namespace {

struct Terms {
    std::vector<std::vector<ulong>> exps;
    std::vector<fmpz> coeffs;
    explicit Terms(const fmpz_mpoly_t A, const fmpz_mpoly_ctx_t ctx) {
        const slong n = ctx->minfo->nvars, length = fmpz_mpoly_length(A, ctx);
        exps.assign(static_cast<size_t>(length), std::vector<ulong>(static_cast<size_t>(n)));
        coeffs.resize(static_cast<size_t>(length));
        for (slong i = 0; i < length; ++i) {
            fmpz_mpoly_get_term_exp_ui(exps[i].data(), A, i, ctx);
            fmpz_init(&coeffs[i]);
            fmpz_mpoly_get_term_coeff_fmpz(&coeffs[i], A, i, ctx);
        }
    }
    ~Terms() {
        for (auto& c : coeffs) fmpz_clear(&c);
    }
    Terms(const Terms&) = delete;
    Terms& operator=(const Terms&) = delete;
    void norm(fmpz_t out) const {
        fmpz_zero(out);
        for (const auto& c : coeffs) {
            if (fmpz_sgn(&c) < 0) fmpz_sub(out, out, &c);
            else fmpz_add(out, out, &c);
        }
    }
};

class Primes {
    ulong next_ = ulong(1) << 31;
public:
    ulong operator()() {
        do next_ -= next_ == (ulong(1) << 31) ? 1 : 2;
        while (!n_is_prime(next_));
        return next_;
    }
};

// The grid and the evaluation of one polynomial's v-coefficients on it.
struct Grid {
    std::vector<slong> vars;  // the variables W
    std::vector<ulong> sides; // d_w + 1
    size_t points = 1;
};

// Coefficients of v^j (j = 0..degree) of the polynomial at grid point `point`.
void evaluate(const Terms& terms, const Grid& grid, slong v, size_t point, const std::vector<std::vector<ulong>>& powers,
              const std::vector<ulong>& residues, nmod_t mod, std::vector<ulong>& out) {
    std::fill(out.begin(), out.end(), 0);
    std::vector<ulong> coordinates(grid.vars.size());
    for (size_t k = 0, rest = point; k < grid.vars.size(); ++k) {
        coordinates[k] = rest % grid.sides[k];
        rest /= grid.sides[k];
    }
    for (size_t t = 0; t < terms.exps.size(); ++t) {
        ulong value = residues[t];
        for (size_t k = 0; k < grid.vars.size() && value; ++k) {
            const ulong e = terms.exps[t][static_cast<size_t>(grid.vars[k])];
            value = nmod_mul(value, powers[k][coordinates[k] * (powers[k].size() / grid.sides[k]) + e], mod);
        }
        auto& slot = out[terms.exps[t][static_cast<size_t>(v)]];
        slot = nmod_add(slot, value, mod);
    }
}

// The inverse of the Vandermonde matrix V[a][e] = a^e of the points
// 0..side-1, in O(side^2): its column a holds the coefficients of the
// Lagrange basis polynomial L_a = M(x) / ((x - a) M'(a)), M = prod (x - a).
void inverse_vandermonde(nmod_mat_t inverse, ulong side, nmod_t mod) {
    std::vector<ulong> master(side + 1, 0), quotient(side);
    master[0] = 1;  // coefficients in increasing degree
    for (ulong a = 0; a < side; ++a) {
        const ulong minus = nmod_neg(a % mod.n, mod);
        for (ulong e = a + 1; e > 0; --e) master[e] = nmod_add(master[e - 1], nmod_mul(master[e], minus, mod), mod);
        master[0] = nmod_mul(master[0], minus, mod);
    }
    for (ulong a = 0; a < side; ++a) {
        // Synthetic division of M by (x - a), from the top coefficient down.
        ulong carry = 0;
        for (ulong e = side; e > 0; --e) {
            carry = nmod_add(master[e], nmod_mul(carry, a % mod.n, mod), mod);
            quotient[e - 1] = carry;
        }
        ulong value = 0;  // quotient(a) = M'(a)
        for (ulong e = side; e > 0; --e) value = nmod_add(nmod_mul(value, a % mod.n, mod), quotient[e - 1], mod);
        const ulong scale = n_invmod(value, mod.n);
        for (ulong e = 0; e < side; ++e) nmod_mat_entry(inverse, e, a) = nmod_mul(quotient[e], scale, mod);
    }
}

// Apply the inverse Vandermonde matrix along one axis of the value tensor:
// one product of a side x side matrix with the tensor folded to
// side x (points / side).
void interpolate_axis(std::vector<ulong>& values, size_t inner, ulong side, nmod_t mod) {
    const size_t outer = values.size() / (inner * side);
    nmod_mat_t inverse, folded, product;
    nmod_mat_init(inverse, static_cast<slong>(side), static_cast<slong>(side), mod.n);
    inverse_vandermonde(inverse, side, mod);
    nmod_mat_init(folded, static_cast<slong>(side), static_cast<slong>(outer * inner), mod.n);
    nmod_mat_init(product, static_cast<slong>(side), static_cast<slong>(outer * inner), mod.n);
    for (size_t o = 0; o < outer; ++o)
        for (ulong a = 0; a < side; ++a)
            for (size_t i = 0; i < inner; ++i)
                nmod_mat_entry(folded, a, o * inner + i) = values[(o * side + a) * inner + i];
    modular::mul(product, inverse, folded);
    for (size_t o = 0; o < outer; ++o)
        for (ulong e = 0; e < side; ++e)
            for (size_t i = 0; i < inner; ++i)
                values[(o * side + e) * inner + i] = nmod_mat_entry(product, e, o * inner + i);
    nmod_mat_clear(inverse);
    nmod_mat_clear(folded);
    nmod_mat_clear(product);
}

}  // namespace

bool resultant(fmpq_mpoly_t r, const fmpq_mpoly_t f, const fmpq_mpoly_t g, slong v, const fmpq_mpoly_ctx_t ctx) {
    if (!device::runtime()) return false;
    const auto start = std::chrono::steady_clock::now();
    const auto* zctx = ctx->zctx;
    const slong nvars = zctx->minfo->nvars;
    std::vector<slong> fdeg(static_cast<size_t>(nvars)), gdeg(static_cast<size_t>(nvars));
    if (fmpq_mpoly_is_zero(f, ctx) || fmpq_mpoly_is_zero(g, ctx)) return false;
    fmpz_mpoly_degrees_si(fdeg.data(), f->zpoly, zctx);
    fmpz_mpoly_degrees_si(gdeg.data(), g->zpoly, zctx);
    const slong m = fdeg[v], n = gdeg[v], size = m + n;
    if (m < 1 || n < 1 || size > 1024) return false;

    Grid grid;
    for (slong w = 0; w < nvars; ++w) {
        if (w == v || (fdeg[w] <= 0 && gdeg[w] <= 0)) continue;
        const double side = static_cast<double>(n) * std::max<slong>(fdeg[w], 0) + static_cast<double>(m) * std::max<slong>(gdeg[w], 0) + 1;
        if (side * static_cast<double>(grid.points) > double(1 << 22)) return false;
        grid.vars.push_back(w);
        grid.sides.push_back(static_cast<ulong>(side));
        grid.points *= static_cast<size_t>(side);
    }
    Terms F(f->zpoly, zctx), G(g->zpoly, zctx);
    fmpz_t bound, norm, power, modulus;
    fmpz_init(bound);
    fmpz_init(norm);
    fmpz_init(power);
    fmpz_init_set_ui(modulus, 1);
    F.norm(norm);
    fmpz_pow_ui(bound, norm, static_cast<ulong>(n));
    G.norm(norm);
    fmpz_pow_ui(power, norm, static_cast<ulong>(m));
    fmpz_mul(bound, bound, power);
    fmpz_mul_ui(bound, bound, 2);
    const double primes_needed = static_cast<double>(fmpz_bits(bound)) / 30.0 + 1;
    const double work = primes_needed * static_cast<double>(grid.points) * size * size * size;
    if (primes_needed > 4096 || !device::worthwhile(work, 1 << 24)) {
        fmpz_clear(bound);
        fmpz_clear(norm);
        fmpz_clear(power);
        fmpz_clear(modulus);
        return false;
    }

    std::vector<fmpz> coefficients(grid.points);
    for (auto& c : coefficients) fmpz_init(&c);
    // The primes whose product first exceeds 2B.
    std::vector<ulong> moduli;
    {
        Primes primes;
        while (fmpz_cmp(modulus, bound) <= 0) {
            moduli.push_back(primes());
            fmpz_mul_ui(modulus, modulus, moduli.back());
        }
        fmpz_one(modulus);
    }
    struct Image {
        nmod_t mod;
        std::vector<ulong> fres, gres, values;
        std::vector<std::vector<ulong>> powers;
    };
    std::vector<Image> images(moduli.size());
    for (size_t q = 0; q < moduli.size(); ++q) {
        auto& image = images[q];
        const ulong p = moduli[q];
        nmod_init(&image.mod, p);
        for (const auto& c : F.coeffs) image.fres.push_back(fmpz_fdiv_ui(&c, p));
        for (const auto& c : G.coeffs) image.gres.push_back(fmpz_fdiv_ui(&c, p));
        // powers[k][a * stride + e] = a^e for the grid coordinates of variable k.
        image.powers.resize(grid.vars.size());
        for (size_t k = 0; k < grid.vars.size(); ++k) {
            const auto w = static_cast<size_t>(grid.vars[k]);
            const ulong stride = static_cast<ulong>(std::max(fdeg[w], gdeg[w]) + 1);
            image.powers[k].resize(grid.sides[k] * stride);
            for (ulong a = 0; a < grid.sides[k]; ++a) {
                ulong value = 1;
                for (ulong e = 0; e < stride; ++e) {
                    image.powers[k][a * stride + e] = value;
                    value = nmod_mul(value, a % p, image.mod);
                }
            }
        }
        image.values.resize(grid.points);
    }
    // One batch of Sylvester matrices for every (prime, point), in chunks of
    // at most 2^26 residues, so the device runs all primes together.
    const size_t total = grid.points * moduli.size();
    const size_t chunk = std::max<size_t>(1, (size_t(1) << 26) / static_cast<size_t>(size * size));
    std::vector<ulong> fv(static_cast<size_t>(m + 1)), gv(static_cast<size_t>(n + 1));
    for (size_t first = 0; first < total; first += chunk) {
        const size_t count = std::min(chunk, total - first);
        std::vector<nmod_mat_struct> batch(count);
        std::vector<nmod_mat_struct*> pointers;
        for (size_t i = 0; i < count; ++i) {
            const size_t q = (first + i) / grid.points, point = (first + i) % grid.points;
            const auto& image = images[q];
            nmod_mat_init(&batch[i], size, size, moduli[q]);
            evaluate(F, grid, v, point, image.powers, image.fres, image.mod, fv);
            evaluate(G, grid, v, point, image.powers, image.gres, image.mod, gv);
            // Rows 0..n-1 hold f_m..f_0 shifted right; rows n..n+m-1 hold g_n..g_0.
            for (slong row = 0; row < n; ++row)
                for (slong j = 0; j <= m; ++j) nmod_mat_entry(&batch[i], row, row + j) = fv[static_cast<size_t>(m - j)];
            for (slong row = 0; row < m; ++row)
                for (slong j = 0; j <= n; ++j) nmod_mat_entry(&batch[i], n + row, row + j) = gv[static_cast<size_t>(n - j)];
            pointers.push_back(&batch[i]);
        }
        const auto echelons = modular::echelon_batch(pointers);
        for (size_t i = 0; i < count; ++i) {
            images[(first + i) / grid.points].values[(first + i) % grid.points] = echelons[i].det;
            nmod_mat_clear(&batch[i]);
        }
    }
    int64_t used = 0;
    for (size_t q = 0; q < moduli.size(); ++q) {
        auto& values = images[q].values;
        const ulong p = moduli[q];
        // Coefficients modulo p: the first grid axis varies fastest.
        size_t inner = 1;
        for (size_t k = 0; k < grid.vars.size(); ++k) {
            interpolate_axis(values, inner, grid.sides[k], images[q].mod);
            inner *= grid.sides[k];
        }
        for (size_t i = 0; i < grid.points; ++i) {
            if (fmpz_is_one(modulus)) {
                fmpz_set_ui(&coefficients[i], values[i]);
                if (values[i] > p / 2) fmpz_sub_ui(&coefficients[i], &coefficients[i], p);
            } else {
                fmpz_CRT_ui(&coefficients[i], &coefficients[i], modulus, values[i], p, 1);
            }
        }
        fmpz_mul_ui(modulus, modulus, p);
        ++used;
    }

    // Res_v(f, g) = c_f^n c_g^m Res_v(F, G).
    fmpq_mpoly_t value;
    fmpq_mpoly_init(value, ctx);
    std::vector<ulong> exps(static_cast<size_t>(nvars), 0);
    for (size_t i = 0; i < grid.points; ++i) {
        if (fmpz_is_zero(&coefficients[i])) continue;
        for (size_t k = 0, rest = i; k < grid.vars.size(); ++k) {
            exps[static_cast<size_t>(grid.vars[k])] = rest % grid.sides[k];
            rest /= grid.sides[k];
        }
        fmpq_mpoly_push_term_fmpz_ui(value, &coefficients[i], exps.data(), ctx);
    }
    fmpq_mpoly_sort_terms(value, ctx);
    fmpq_mpoly_combine_like_terms(value, ctx);
    fmpq_t scale, factor;
    fmpq_init(scale);
    fmpq_init(factor);
    fmpq_pow_si(scale, f->content, n);
    fmpq_pow_si(factor, g->content, m);
    fmpq_mul(scale, scale, factor);
    fmpq_mpoly_scalar_mul_fmpq(value, value, scale, ctx);
    fmpq_mpoly_swap(r, value, ctx);
    fmpq_mpoly_clear(value, ctx);
    fmpq_clear(scale);
    fmpq_clear(factor);
    for (auto& c : coefficients) fmpz_clear(&c);
    fmpz_clear(bound);
    fmpz_clear(norm);
    fmpz_clear(power);
    fmpz_clear(modulus);

    std::ostringstream details;
    details << "{\"algorithm\":\"evaluation\",\"sylvester_size\":" << size << ",\"grid_points\":" << grid.points
            << ",\"primes\":" << used << ",\"elapsed_ns\":"
            << std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count()
            << "}";
    device::stage("resultant", details.str());
    return true;
}

}  // namespace atlas::device_algebra
