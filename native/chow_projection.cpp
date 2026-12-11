#include "chow_projection.hpp"
#include "device_matrix.hpp"
#include <flint/nmod_poly_factor.h>
#include <flint/fmpq.h>
#include <flint/fmpz_mpoly.h>

namespace atlas::chow {
using namespace finite_quotient;
// A last-variable product in graded reverse lexicographic order often
// lands directly on a reduced basis head. Read just these border columns.
struct ProjectedBorder {
    nmod_t mod;
    std::vector<std::vector<ulong>> tails;
    explicit ProjectedBorder(ulong p) { nmod_init(&mod, p); }
    const ulong* border_form(int t) const { return tails[t].data(); }

    bool load(const Staircase& q, const std::vector<const Poly*>& polys) {
        tails.resize(q.border.size());
        auto load_column = [&](int target) {
            if (target >= 0) return true;
            const size_t k = -target - 1;
            if (!tails[k].empty()) return true;
            const int g = q.rule[k].lead;
            if (g < 0) return false;
            tails[k].resize(q.size());
            const Poly& f = *polys[g];
            const ulong lead = fmpz_fdiv_ui(&f.c[0].v, mod.n);
            if (!lead) return false;
            const ulong scale = nmod_neg(n_invmod(lead, mod.n), mod);
            for (size_t j = 1; j < f.size(); ++j)
                tails[k][q.tails[g][j - 1]] = nmod_mul(fmpz_fdiv_ui(&f.c[j].v, mod.n), scale, mod);
            return true;
        };
        for (int target : q.target.back())
            if (!load_column(target)) return false;
        for (const auto& target : q.target)
            if (!load_column(target[0])) return false;
        return true;
    }
};

// Only the transposed multiplication by the last variable is needed. Its
// shifted unit columns cost one copy. Every coordinate shares this sequence.
template <class Border> bool project(const Staircase& q, const Border& image, std::vector<ulong>& values) {
    const int d = q.size(), n = q.R->n;
    const ulong p = image.mod.n;
    std::vector<int> dense_row(q.border.size(), -1), borders;
    auto collect = [&](int target) {
        if (target >= 0) return;
        const int border = -target - 1;
        if (dense_row[border] >= 0) return;
        dense_row[border] = static_cast<int>(borders.size());
        borders.push_back(border);
    };
    for (int target : q.target.back()) collect(target);
    for (const auto& target : q.target) collect(target[0]);
    Matrix columns(borders.size(), d, p), products(borders.size(), 1, p), current(d, 1, p), next(d, 1, p);
    for (size_t i = 0; i < borders.size(); ++i)
        for (int j = 0; j < d; ++j) nmod_mat_entry(columns.a, i, j) = image.border_form(borders[i])[j];
    u64 state = 17;
    for (int j = 0; j < d; ++j) {
        state = (state * 48271) % 2147483647;
        nmod_mat_entry(current.a, j, 0) = state % p;
    }
    std::vector<std::vector<ulong>> moments(n, std::vector<ulong>(2 * d));
    auto coefficient = [&](int target) {
        return target >= 0 ? nmod_mat_entry(current.a, target, 0)
                           : nmod_mat_entry(products.a, dense_row[-target - 1], 0);
    };
    for (int k = 0; k < 2 * d; ++k) {
        if (!(k % 32)) check_deadline();
        if (!borders.empty()) modular::mul(products.a, columns.a, current.a);
        moments[0][k] = nmod_mat_entry(current.a, 0, 0);
        if (k < d)
            for (int v = 0; v < n - 1; ++v) moments[v + 1][k] = coefficient(q.target[v][0]);
        for (int j = 0; j < d; ++j) nmod_mat_entry(next.a, j, 0) = coefficient(q.target.back()[j]);
        nmod_mat_swap(current.a, next.a);
    }
    ModPoly h(p), reciprocal(p), factor(p), series(p), product(p), numerator(p);
    nmod_berlekamp_massey_t bm;
    nmod_berlekamp_massey_init(bm, p);
    nmod_berlekamp_massey_add_points(bm, moments[0].data(), 2 * d);
    nmod_berlekamp_massey_reduce(bm);
    nmod_poly_make_monic(h.p, nmod_berlekamp_massey_V_poly(bm));
    nmod_berlekamp_massey_clear(bm);
    if (nmod_poly_degree(h.p) != d) return false;
    values.assign(h.p->coeffs, h.p->coeffs + d);
    nmod_poly_reverse(reciprocal.p, h.p, d + 1);
    for (int v = 0; v < n; ++v) {
        for (int j = 0; j < d; ++j) nmod_poly_set_coeff_ui(series.p, j, moments[v][j]);
        nmod_poly_mullow(product.p, series.p, reciprocal.p, d);
        nmod_poly_reverse(numerator.p, product.p, d);
        if (!v) {
            if (!nmod_poly_invmod(product.p, numerator.p, h.p)) return false;
            nmod_poly_derivative(numerator.p, h.p);
            if (!nmod_poly_is_squarefree(h.p)) return false;
            nmod_poly_mulmod(factor.p, product.p, numerator.p, h.p);
        } else {
            nmod_poly_mulmod(product.p, factor.p, numerator.p, h.p);
            for (int j = 0; j < d; ++j) values.push_back(nmod_poly_get_coeff_ui(product.p, j));
        }
    }
    return true;
}

bool project_basis(const Staircase& q, const std::vector<const Poly*>& basis, ulong p, std::vector<ulong>& values,
                   bool allow_border_recursion) {
    ProjectedBorder sparse(p);
    if (sparse.load(q, basis)) return project(q, sparse, values);
    if (!allow_border_recursion) return false;
    Image image(q, p);
    return image.load(basis) && project(q, image, values);
}

// Reconstruct H and all H' x_i mod H with one common integral scale.
bool reconstruct(const std::vector<Z>& residues, const Z& modulus, int d, std::vector<IntPoly>& tuple) {
    std::vector<Z> nums(residues.size()), dens(residues.size());
    Z scale, factor;
    fmpz_one(&scale.v);
    for (size_t j = 0; j < residues.size(); ++j) {
        if (!_fmpq_reconstruct_fmpz(&nums[j].v, &dens[j].v, &residues[j].v, &modulus.v)) return false;
        fmpz_lcm(&scale.v, &scale.v, &dens[j].v);
        if (fmpz_cmp(&scale.v, &modulus.v) >= 0) return false;
    }
    for (size_t j = 0; j < residues.size(); ++j) {
        fmpz_divexact(&factor.v, &scale.v, &dens[j].v);
        fmpz_mul(&nums[j].v, &nums[j].v, &factor.v);
        fmpz_poly_set_coeff_fmpz(tuple[j / d].p, j % d, &nums[j].v);
    }
    fmpz_poly_set_coeff_fmpz(tuple[0].p, d, &scale.v);
    return true;
}

struct Form {
    fmpz_mpoly_ctx_t ctx;
    fmpz_mpoly_t f;
    explicit Form(int n) {
        fmpz_mpoly_ctx_init(ctx, n, ORD_DEGREVLEX);
        fmpz_mpoly_init(f, ctx);
    }
    ~Form() {
        fmpz_mpoly_clear(f, ctx);
        fmpz_mpoly_ctx_clear(ctx);
    }
};

// Clearing H' before composition keeps the integers small. Gauss's lemma
// permits exact integer division by the primitive part of H.
bool vanishes(const Ring& homogeneous, const std::vector<Poly>& forms, std::vector<IntPoly>& tuple) {
    IntPoly primitive, derivative, last, composition, quotient;
    fmpz_poly_primitive_part(primitive.p, tuple[0].p);
    fmpz_poly_derivative(derivative.p, tuple[0].p);
    fmpz_poly_shift_left(last.p, derivative.p, 1);
    std::vector<fmpz_poly_struct*> subs;
    for (size_t v = 1; v < tuple.size(); ++v) subs.push_back(tuple[v].p);
    subs.push_back(last.p);
    subs.push_back(derivative.p);
    Form lifted(homogeneous.n);
    for (const Poly& g : forms) {
        check_deadline();
        fmpz_mpoly_zero(lifted.f, lifted.ctx);
        for (size_t k = 0; k < g.size(); ++k) {
            ulong e[MAX_VARIABLES];
            const u64* m = &g.m[k * homogeneous.stride];
            for (int v = 0; v < homogeneous.n; ++v) e[v] = Ring::field(m, homogeneous.position(v));
            fmpz_mpoly_set_coeff_fmpz_ui(lifted.f, &g.c[k].v, e, lifted.ctx);
        }
        if (!fmpz_mpoly_compose_fmpz_poly(composition.p, lifted.f, subs.data(), lifted.ctx) ||
            !fmpz_poly_divides(quotient.p, composition.p, primitive.p))
            return false;
    }
    return true;
}

bool affine_support(const Ring& h, const Ring& affine, const std::vector<u64>& support, Poly& output) {
    if (support.empty() || Ring::field(support.data(), h.position(affine.n))) return false;
    output.c.resize(support.size() / h.stride);
    output.m.resize(output.size() * affine.stride);
    for (size_t j = 0; j < output.size(); ++j) {
        long exponents[MAX_VARIABLES];
        h.unpack(support.data() + j * h.stride, exponents);
        affine.pack(output.m.data() + j * affine.stride, exponents);
    }
    return true;
}
} // namespace atlas::chow
