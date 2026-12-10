// A presented finite coefficient field K = F_p[a]/m, independent of any
// geometric coordinates. A scalar code is the base-p packing of the unique
// power-basis representative of degree < deg(m). Codes are never integer
// coefficients. Across the public polynomial ABI the scalar has its own last
// exponent column; only geometric columns participate in derivatives and maps.
#pragma once
#include "prime_field.hpp"
#include <json/json.h>
#include <memory>

namespace atlas::prime {
Json::Value integer_json(const mpz_class &);
Json::Value finite_field_declaration(const Json::Value &order, const std::string &name,
                                     const Json::Value &modulus);
struct Extension {
    mpz_class p, order;
    std::string name;
    std::vector<mpz_class> modulus;
    Json::Value declaration;
    explicit Extension(const Json::Value &validated);
    mpz_class add(const mpz_class &, const mpz_class &, bool subtract = false) const;
    mpz_class multiply(const mpz_class &, const mpz_class &) const;
    mpz_class power(mpz_class, mpz_class) const;
    mpz_class inverse(const mpz_class &) const;
    void normalize(fmpq_mpoly_t, size_t width, bool invert = false) const;
    local::Polynomial fold(const local::Polynomial &) const;
    local::Polynomial expand(const local::Polynomial &) const;
};
// Verify the complete saved presentation before using it, including on replay.
std::shared_ptr<const Extension> read_extension(const Json::Value &, const Field &);
local::Polynomial parse(const Field &, const std::vector<std::string> &, const std::string &,
                        const Extension *);
} // namespace atlas::prime
