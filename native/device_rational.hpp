// Exact linear algebra over Q from batches of prime fields (layer L3 of
// native/DEVICE.md).
//
// The reduced row echelon form of an integer matrix A is computed modulo
// many primes at once (one device program per prime), combined by the
// Chinese remainder theorem, reconstructed as rationals and certified:
// with pivot columns pc found modulo a prime, N/d is the echelon form of A
// exactly when d A = A[:, pc] N. Indeed every row of A then lies in the row
// space of N, and the rank over Q is at least the rank modulo any prime.
// Determinants use enough primes to exceed twice the Hadamard bound.
//
// Every function returns the value of its FLINT counterpart. Without a
// device runtime, or when the device declines, FLINT computes it.
#pragma once

// GMP first, so FLINT declares its mpz conversions for every includer.
#include <gmp.h>
#include <flint/fmpz.h>
#include <flint/fmpz_mat.h>

#include <vector>

namespace atlas::rational {

struct Echelon {
    slong rank = 0;
    std::vector<slong> pivots;
    fmpz_mat_t numerators;  // rank x cols, the echelon form times den
    fmpz_t den;             // positive common denominator
    Echelon(slong rows, slong cols);
    ~Echelon();
    Echelon(const Echelon&) = delete;
    Echelon& operator=(const Echelon&) = delete;
};

// The certified multimodular echelon form, or false when the device layer
// is unavailable or the primes it allows did not suffice.
bool multimodular_echelon(Echelon& out, const fmpz_mat_t A);

// Whether the request's device takes the multimodular forms of A.
bool offered(const fmpz_mat_t A);

// fmpz_mat_rref: R / den is the reduced row echelon form; returns the rank.
// The representation (R, den) may differ from FLINT's by a common factor.
slong rref(fmpz_mat_t R, fmpz_t den, const fmpz_mat_t A);
// Write an integral basis of the rational nullspace in the first
// nullity columns of an n by n matrix, where n is the width of A.
slong nullspace(fmpz_mat_t kernel, const fmpz_mat_t A);
slong rank(const fmpz_mat_t A);
void det(fmpz_t d, const fmpz_mat_t A);

}  // namespace atlas::rational
