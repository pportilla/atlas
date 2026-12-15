#pragma once

#include "local_basis.hpp"
#include <istream>
#include <json/value.h>
#include <optional>
#include <string>

namespace atlas::quotient_ring { class Ring; }

namespace atlas::primary {
using local::Basis;
using local::Polynomial;
using local::Powers;
struct Component { Basis primary; Basis prime; };
using Components = std::vector<Component>;

// Bound optional decomposition work, including recursively requested bases
// and intersections. Ordinary primary decomposition runs without this scope.
class CertificateBudget {
    size_t remaining_;
    size_t* previous_;
    size_t previous_bits_;
public:
    explicit CertificateBudget(size_t work, size_t coefficient_bits = 2048);
    ~CertificateBudget();
    CertificateBudget(const CertificateBudget&) = delete;
};

// Shared exact ideal arithmetic. The dimension routine takes a lex Gröbner basis.
bool member_lex(const Polynomial& f, const Basis& lex_basis);
// Deduct the number of divisor terms used. nullopt means the budget ran out.
std::optional<bool> member_lex(const Polynomial& f, const Basis& lex_basis, size_t& remaining);
Basis radical_lex(const Basis& rows, size_t width);
Basis intersection_lex(const Basis& a, const Basis& b, size_t width);
// The same ideal by a grevlex basis: the auxiliary variable is eliminated by
// an order that compares it before grevlex in the others.
Basis intersection_grevlex(const Basis& a, const Basis& b, size_t width);
Basis saturate_lex(const Basis& rows, const Polynomial& h, size_t width);
// A Gröbner basis of the elimination ideal of the first `eliminated` of the
// `width` variables, for the order that compares the degree in the next
// variable first and then grevlex. The rows keep all `width` variables, with
// zero exponents in the eliminated block. The block is removed one variable
// at a time through elimination orders, which is far cheaper than lex.
Basis eliminate_block(const Basis& rows, size_t width, size_t eliminated);
// A grevlex Gröbner basis of I : h^infinity, saturating by the distinct
// irreducible factors of h one at a time through elimination orders instead
// of lex: for callers that only need generators of the saturation.
Basis saturate_grevlex(const Basis& rows, const Polynomial& h, size_t width);
// The same reduced lex basis of I : (product of the factors)^infinity,
// saturating by one factor at a time (fewest terms first).
Basis saturate_lex(const Basis& rows, const std::vector<Polynomial>& factors, size_t width);
int dimension_lex(const Basis& rows, size_t width);
Polynomial multiply(const Polynomial& a, const Polynomial& b);
// The exact quotient f/g, or nullopt when g does not divide f (g nonzero).
std::optional<Polynomial> divides(const Polynomial& f, const Polynomial& g, size_t width);
Basis reduced(const Basis& rows, size_t width, bool lex);
Basis reduced(const Basis& rows, size_t width, bool lex, bool modular);
// Factors are lex-monic by default. With an output unit, use primitive
// integral representatives whose product with that unit recovers f.
std::vector<std::pair<Polynomial, mpz_class>> factors(const Polynomial& f, size_t width,
                                                     mpq_class* primitive_unit = nullptr);
Polynomial power(Polynomial f, mpz_class exponent, size_t width);
// Replace one coordinate by its image in the ring of result_width variables.
// Reuse the power table for successive inputs under the same substitution.
Polynomial substitute(const Polynomial& f, size_t axis, const Polynomial& image,
                      size_t result_width, std::map<mpz_class, Polynomial>& powers);
std::optional<Components> split_comaximal(const Basis& rows, size_t width, bool lex);
std::optional<Components> special_decomposition(const Basis& rows, size_t width, bool lex);
Components decompose(const Basis& rows, size_t width, bool lex);
// Minimal primes only. Containments are tested in lex order before conversion.
std::vector<Basis> minimal_primes(const Basis& rows, size_t width, bool lex);
using FractionMap = std::vector<std::pair<Polynomial,Polynomial>>;
// Test inside the source coordinate ring, after clearing denominators which
// have already been certified regular at this generic point.
bool vanishes_under_map(const Polynomial& f, const FractionMap& images,
                        const quotient_ring::Ring& source, size_t width);
Json::Value prepare_overlap(const Json::Value& input);
// One direction of prepare_overlap: from the closed overlap `graph` of a left
// chart of `left` coordinates and a right one of `right`, the coordinates of
// the right chart on the left one (with `reverse`, of the left on the right).
Json::Value overlap_map(const Basis& graph, size_t left, size_t right, bool reverse);
// The coordinate fractions of such a map at the generic point of `prime` (a
// lex basis on the source chart), or nullopt where the map is not regular there.
std::optional<FractionMap> regular_overlap_map(const Json::Value& map, const Basis& prime, size_t from, size_t to);
int generic_overlap(const Json::Value& input);
std::string operation(std::istream& input, const std::string& op);
}
