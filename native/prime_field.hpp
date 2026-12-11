// Exact coefficient arithmetic for polynomial rings over the prime field F_p.
// A sparse row uses Atlas's arbitrary-width exponent vectors. Its coefficients
// are represented by their unique integers in [0,p), including after division.
#pragma once
#include "local_io.hpp"
#include <flint/fmpq_mpoly.h>

namespace atlas::prime {
struct Extension;
class Field {
    mpz_class modulus_;
    fmpz_t p_;

  public:
    explicit Field(const std::string& decimal);
    Field(const Field&) = delete;
    Field& operator=(const Field&) = delete;
    ~Field() { fmpz_clear(p_); }
    const mpz_class& modulus() const { return modulus_; }
    mpz_class residue(const mpq_class& coefficient) const;
    void reduce(local::Polynomial& polynomial) const;
    void reduce(fmpq_mpoly_t polynomial, const fmpq_mpoly_ctx_t ctx) const;
    void power(fmpq_mpoly_t polynomial, const fmpz_t exponent, const fmpq_mpoly_ctx_t ctx, const Extension *extension = nullptr) const;
};

// Evaluate the Atlas polynomial grammar with reduction after each operation.
local::Polynomial parse(const Field&, const std::vector<std::string>& names, const std::string& source);
} // namespace atlas::prime
