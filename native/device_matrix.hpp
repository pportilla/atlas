// Dense linear algebra over prime fields Z/p, p < 2^63, on the CPU or a device.
//
// This is layer L2 of native/DEVICE.md. Every function returns exactly the
// value of its FLINT counterpart, so call sites can replace nmod_mat_rref,
// nmod_mat_rank, nmod_mat_det, nmod_mat_nullspace and nmod_mat_mul without
// changing results. When the request installed a device runtime, primes are
// below 2^31 and the work is large enough, the computation runs on the
// device (triton_matrix.cpp); any device failure recomputes on the CPU.
#pragma once

// GMP first, so FLINT declares its mpz conversions for every includer.
#include <gmp.h>
#include <flint/nmod_mat.h>

#include <vector>

namespace atlas::modular {

struct Echelon {
    slong rank = 0;
    std::vector<slong> pivots;  // pivot columns in increasing order
    // rows[i] is the original index of output row i. The first `rank`
    // rows supplied the pivots and are independent. When pivot_cols is
    // below the column count the order of the remaining rows is unspecified.
    std::vector<slong> rows;
    // Determinant of the leading square block when rows == pivot_cols, else 0.
    ulong det = 0;
};

// Reduce each matrix to reduced row echelon form in place, with pivots
// searched in the first pivot_cols columns (all columns when negative).
// The matrices may have different shapes and primes.
std::vector<Echelon> echelon_batch(const std::vector<nmod_mat_struct*>& matrices, slong pivot_cols = -1);
Echelon echelon(nmod_mat_t matrix, slong pivot_cols = -1);

// Drop-in replacements with FLINT's results.
slong rref(nmod_mat_t matrix);
slong rank(const nmod_mat_t matrix);
ulong det(const nmod_mat_t matrix);
slong nullspace(nmod_mat_t kernel, const nmod_mat_t matrix);
void mul(nmod_mat_t product, const nmod_mat_t left, const nmod_mat_t right);

// Whether the request's device takes an echelon form of this matrix. Call
// sites with a faster specialized host routine use it to choose.
bool offered(const nmod_mat_t matrix);

// Batched forms: one device launch for many matrices of one shape.
std::vector<slong> ranks(const std::vector<const nmod_mat_struct*>& matrices);
std::vector<ulong> dets(const std::vector<const nmod_mat_struct*>& matrices);
// products[i] = lefts[i] * rights[i], or lefts[i] * rights[0] for one right factor.
void mul_batch(const std::vector<nmod_mat_struct*>& products, const std::vector<const nmod_mat_struct*>& lefts,
               const std::vector<const nmod_mat_struct*>& rights);

// The host algorithm the device kernel mirrors: Gauss-Jordan elimination
// choosing, in each column, the first remaining row with a nonzero entry.
Echelon echelon_host(nmod_mat_t matrix, slong pivot_cols = -1);

}  // namespace atlas::modular
