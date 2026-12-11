// Certify membership in a finite complete intersection using the norm
// resultant and Frobenius orbits. Full proof in native/chow-basis.md.
#include "chow_basis.hpp"
#include "chow_projection.hpp"
#include <flint/nmod_poly_factor.h>
#include <bitset>
#include <future>
#include <map>

namespace atlas {
using namespace finite_quotient;
using namespace chow;
namespace {
constexpr int max_norm_dimension = 1024;
struct OrbitImage {
    ulong prime = 0;
    std::vector<std::vector<ulong>> factors;
    std::map<int, std::vector<ulong>> small;
};

// The smaller factors suggest rational subfamilies. The exact test on
// generators and candidate rows decides whether any lifted family is usable.
OrbitImage orbit_image(const Staircase& q, const std::vector<const Poly*>& basis, ulong p) {
    OrbitImage out;
    std::vector<ulong> values;
    if (!project_basis(q, basis, p, values, false)) return out;
    const int d = q.size();
    ModPoly h(p), low(p), derivative(p), inverse(p), multiplier(p), rhs(p), temp(p);
    for (int j = 0; j < d; ++j) nmod_poly_set_coeff_ui(h.p, j, values[j]);
    nmod_poly_set_coeff_ui(h.p, d, 1);
    struct Factors {
        nmod_poly_factor_t list;
        Factors() { nmod_poly_factor_init(list); }
        ~Factors() { nmod_poly_factor_clear(list); }
    } factors;
    nmod_poly_factor(factors.list, h.p);
    for (long j = 0; j < factors.list->num; ++j) {
        const auto* f = factors.list->p + j;
        out.factors.emplace_back(f->coeffs, f->coeffs + f->length);
    }
    std::sort(out.factors.begin(), out.factors.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });
    out.prime = p;
    nmod_poly_one(low.p);
    for (size_t i = 0; i < out.factors.size(); ++i) {
        const auto& f = out.factors[i];
        if (nmod_poly_degree(low.p) + static_cast<long>(f.size()) - 1 > 16) break;
        nmod_poly_zero(rhs.p);
        for (size_t j = 0; j < f.size(); ++j) nmod_poly_set_coeff_ui(rhs.p, j, f[j]);
        nmod_poly_mul(low.p, low.p, rhs.p);
        if (i + 1 < out.factors.size() && out.factors[i + 1].size() == f.size()) continue;
        const int size = nmod_poly_degree(low.p);
        auto& row = out.small[size];
        row.assign(low.p->coeffs, low.p->coeffs + size);
        nmod_poly_derivative(derivative.p, h.p);
        nmod_poly_invmod(inverse.p, derivative.p, low.p);
        nmod_poly_derivative(derivative.p, low.p);
        nmod_poly_mulmod(multiplier.p, inverse.p, derivative.p, low.p);
        for (int v = 1; v < q.R->n; ++v) {
            nmod_poly_zero(rhs.p);
            for (int j = 0; j < d; ++j) nmod_poly_set_coeff_ui(rhs.p, j, values[v * d + j]);
            nmod_poly_rem(temp.p, rhs.p, low.p);
            nmod_poly_mulmod(rhs.p, temp.p, multiplier.p, low.p);
            for (int j = 0; j < size; ++j) row.push_back(nmod_poly_get_coeff_ui(rhs.p, j));
        }
    }
    return out;
}

bool excludes_small_support(const std::vector<OrbitImage>& images, int need, const IntPoly* excluded) {
    std::bitset<max_norm_dimension + 1> possible;
    possible.set();
    for (const OrbitImage& image : images) {
        if (!image.prime) continue;
        ModPoly small(image.prime), factor(image.prime), rem(image.prime);
        if (excluded) {
            fmpz_poly_get_nmod_poly(small.p, excluded->p);
            if (nmod_poly_degree(small.p) != fmpz_poly_degree(excluded->p)) continue;
        }
        std::bitset<max_norm_dimension + 1> sizes(1);
        for (const auto& f : image.factors) {
            if (excluded && static_cast<long>(f.size()) <= small.p->length) {
                nmod_poly_zero(factor.p);
                for (size_t j = 0; j < f.size(); ++j) nmod_poly_set_coeff_ui(factor.p, j, f[j]);
                nmod_poly_rem(rem.p, small.p, factor.p);
                if (nmod_poly_is_zero(rem.p)) continue;
            }
            sizes |= sizes << (f.size() - 1);
        }
        possible &= sizes;
    }
    for (int m = 1; m < need; ++m)
        if (possible[m]) return false;
    return true;
}

// Evaluate all homogeneous rows on a small exact family. With b = lc(H)
// use z = b t so the defining polynomial is integral monic. Homogeneity
// permits scaling every projective coordinate by the same b^degree(H).
bool small_rows_vanish(const Ring& h, const std::vector<Poly>& basis, std::vector<IntPoly>& tuple) {
    const int s = fmpz_poly_degree(tuple[0].p);
    const fmpz* b = fmpz_poly_lead(tuple[0].p);
    IntPoly monic, derivative, last;
    fmpz_poly_derivative(derivative.p, tuple[0].p);
    fmpz_poly_shift_left(last.p, derivative.p, 1);
    std::vector<IntPoly> variables(h.n);
    Z power, scaled;
    for (int v = 0; v < h.n; ++v) {
        const fmpz_poly_struct* source = v < h.n - 2 ? tuple[v + 1].p : v == h.n - 2 ? last.p : derivative.p;
        for (int j = 0; j < source->length; ++j) {
            fmpz_pow_ui(&power.v, b, s - j);
            fmpz_mul(&scaled.v, &power.v, source->coeffs + j);
            fmpz_poly_set_coeff_fmpz(variables[v].p, j, &scaled.v);
        }
    }
    fmpz_poly_set_coeff_ui(monic.p, s, 1);
    for (int j = 0; j < s; ++j) {
        fmpz_pow_ui(&power.v, b, s - 1 - j);
        fmpz_mul(&scaled.v, &power.v, tuple[0].p->coeffs + j);
        fmpz_poly_set_coeff_fmpz(monic.p, j, &scaled.v);
    }
    std::unordered_map<Key, IntPoly, KeyHash> monomials;
    fmpz_poly_one(monomials[Key{}].p);
    std::vector<Key> x(h.n);
    for (int v = 0; v < h.n; ++v) x[v] = variable_key(h, v);
    auto evaluate = [&](auto&& self, const Key& key) -> const IntPoly& {
        auto found = monomials.find(key);
        if (found != monomials.end()) return found->second;
        int v = 0;
        while (!Ring::field(key.data(), h.position(v))) ++v;
        Key previous{};
        h.divide(previous.data(), key.data(), x[v].data());
        const auto& prior = self(self, previous);
        IntPoly product;
        auto& value = monomials[key];
        fmpz_poly_mul(product.p, prior.p, variables[v].p);
        fmpz_poly_rem(value.p, product.p, monic.p);
        return value;
    };
    for (const Poly& g : basis) {
        check_deadline();
        IntPoly sum;
        for (size_t j = 0; j < g.size(); ++j) {
            const auto& m = evaluate(evaluate, key_of(h, g.m.data() + j * h.stride));
            fmpz_poly_scalar_addmul_fmpz(sum.p, m.p, &g.c[j].v);
        }
        if (!fmpz_poly_is_zero(sum.p)) return false;
    }
    return true;
}
} // namespace

bool norm_certificate(const Ring& h, const std::vector<Poly>& forms, const std::vector<Poly>& basis,
                      const std::vector<uint32_t>& primes, const Z& modulus) {
    if (forms.size() != static_cast<size_t>(h.n - 1) || basis.size() < 32 || primes.size() < 5) return false;
    int d = 1;
    for (const Poly& f : forms) {
        if (!f.m[0] || f.m[0] > static_cast<size_t>(max_norm_dimension / d)) return false;
        d *= f.m[0];
    }
    Ring affine;
    affine.init(h.n - 1, 0);
    std::vector<Poly> layout(basis.size());
    std::vector<const Poly*> pointers, coefficients;
    for (size_t i = 0; i < basis.size(); ++i) {
        const Poly& f = basis[i];
        auto& g = layout[i];
        if (f.empty() || f.m[0] > 64 || !affine_support(h, affine, f.m, g)) return false;
        pointers.push_back(&g);
        coefficients.push_back(&f);
    }
    Staircase q;
    if (q.build(affine, pointers, d) != Staircase::FINITE || q.size() != d) return false;
    // log2 |a_m| <= e log2 N + D + m log2 ||g||_1 for the last
    // nonzero coefficient of Res(F, s z^e - g). Every accepted prime
    // contributes p^m, because multiplication by g vanishes modulo p.
    u64 norm_bits = 0;
    auto length_bits = [](const Poly& f) {
        Z sum;
        for (const Z& c : f.c) {
            if (fmpz_sgn(&c.v) < 0)
                fmpz_sub(&sum.v, &sum.v, &c.v);
            else
                fmpz_add(&sum.v, &sum.v, &c.v);
        }
        return static_cast<u64>(fmpz_bits(&sum.v));
    };
    // Row degrees are at most 64. Keep the integer height bound valid
    // even on hosts where a FLINT word or a long has only 32 bits.
    const u64 max_norm_bits = (UINT64_MAX - d) / 64;
    for (const Poly& f : forms) {
        const u64 exponent = d / f.m[0], bits = length_bits(f);
        if (bits > (max_norm_bits - norm_bits) / exponent) return false;
        norm_bits += exponent * bits;
    }
    const u64 modulus_bits = fmpz_bits(&modulus.v) - 1;
    int need = 1;
    for (const Poly& g : basis) {
        const u64 bits = length_bits(g);
        if (bits >= modulus_bits) return false;
        const u64 max_support = (g.m[0] * norm_bits + d) / (modulus_bits - bits);
        if (max_support >= static_cast<u64>(d)) return false;
        need = std::max(need, static_cast<int>(max_support) + 1);
    }
    const Deadline limit = thread_deadline();
    std::vector<OrbitImage> images;
    auto sample = [&](size_t first, size_t count) {
        std::vector<std::future<OrbitImage>> pending;
        // Independent Frobenius factorizations constrain the same rational support.
        try {
            for (size_t k = first; k < std::min(primes.size(), first + count); ++k) {
                pending.push_back(std::async(std::launch::async, [&, k] {
                    struct Cleanup {
                        ~Cleanup() { flint_cleanup(); }
                    } cleanup;
                    WorkerDeadline guard(limit);
                    return orbit_image(q, coefficients, primes[k]);
                }));
            }
        } catch (const std::system_error&) {
        }
        try {
            for (auto& f : pending) images.push_back(f.get());
        } catch (const Expired&) {
            expire();
        }
    };
    sample(0, 4);
    if (std::none_of(images.begin(), images.end(), [](const OrbitImage& im) { return im.prime != 0; })) return false;
    if (excludes_small_support(images, need, nullptr)) return true;
    std::map<int, std::pair<Z, std::vector<Z>>> slots;
    for (const OrbitImage& image : images) {
        for (const auto& [size, values] : image.small) {
            auto& [m, crt] = slots[size];
            if (crt.empty()) {
                crt.resize(values.size());
                fmpz_one(&m.v);
            }
            for (size_t j = 0; j < crt.size(); ++j) fmpz_CRT_ui(&crt[j].v, &crt[j].v, &m.v, values[j], image.prime, 0);
            fmpz_mul_ui(&m.v, &m.v, image.prime);
            std::vector<IntPoly> tuple(affine.n);
            if (reconstruct(crt, m, size, tuple) && excludes_small_support(images, need, &tuple[0]) &&
                vanishes(h, forms, tuple) && small_rows_vanish(h, basis, tuple))
                return true;
        }
    }
    if (need <= 16) {
        for (size_t first = 4; first < std::min<size_t>(primes.size(), 16); first += 4) {
            sample(first, 4);
            if (excludes_small_support(images, need, nullptr)) return true;
        }
    }
    return false;
}

} // namespace atlas
