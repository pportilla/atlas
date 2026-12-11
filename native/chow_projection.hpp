// Shared projection and reconstruction for the two Chow-form certificates.
#pragma once

#include "quotient_staircase.hpp"
#include <flint/fmpz_poly.h>
#include <flint/nmod_poly.h>

namespace atlas::chow {
struct ModPoly {
    nmod_poly_t p;
    explicit ModPoly(ulong prime) { nmod_poly_init(p, prime); }
    ~ModPoly() { nmod_poly_clear(p); }
    ModPoly(const ModPoly&) = delete;
};
struct IntPoly {
    fmpz_poly_t p;
    IntPoly() { fmpz_poly_init(p); }
    ~IntPoly() { fmpz_poly_clear(p); }
    IntPoly(const IntPoly&) = delete;
    IntPoly(IntPoly&& other) noexcept : IntPoly() { fmpz_poly_swap(p, other.p); }
};

bool project_basis(const finite_quotient::Staircase& q, const std::vector<const Poly*>& basis, ulong prime,
                   std::vector<ulong>& values, bool allow_border_recursion);
bool reconstruct(const std::vector<Z>& residues, const Z& modulus, int degree, std::vector<IntPoly>& tuple);
bool vanishes(const Ring& homogeneous, const std::vector<Poly>& forms, std::vector<IntPoly>& tuple);
bool affine_support(const Ring& homogeneous, const Ring& affine, const std::vector<u64>& support, Poly& output);
} // namespace atlas::chow
