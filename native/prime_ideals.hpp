// Affine polynomial algebra over QQ, a prime field, or a presented extension field. Rows use
// arbitrary-width exponents. Bases are reduced and monic, in lex order by default.
#pragma once
#include "finite_extension.hpp"

namespace atlas::prime {
using Poly = local::Polynomial;
using Basis = local::Basis;
using Powers = local::Powers;
using Names = std::vector<std::string>;

struct AffineRing {
    const Field *field; // null for QQ
    Names names;
    // Chart copies share the immutable presentation of a finite extension.
    std::shared_ptr<const Extension> extension{};
    AffineRing(const Field *p, Names variables, std::shared_ptr<const Extension> ext = {})
        : field(p), names(std::move(variables)), extension(std::move(ext)) {}
    AffineRing(const Field &p, Names variables, std::shared_ptr<const Extension> ext = {})
        : AffineRing(&p, std::move(variables), std::move(ext)) {}
    mpq_class subtract(const mpq_class &, const mpq_class &) const;
    mpq_class product(const mpq_class &, const mpq_class &) const;
    mpq_class divide(const mpq_class &, const mpq_class &) const;
    void accumulate(Poly &, const Powers &, const mpq_class &) const;
    Poly one() const { return {{Powers(names.size()), 1}}; }
    Poly variable(size_t index) const;
    Poly read(const std::string &source) const;
    std::string text(const Poly &f) const;
    Poly multiply(const Poly &a, const Poly &b) const;
    Poly difference(Poly a, const Poly &b) const;
    Poly derivative(const Poly &f, size_t i) const;
    Poly substitute(const Poly &f, const Basis &images) const;
    Basis basis(const Basis &generators) const;
    // Sparse finite-field completion with GMP exponents, also for intermediate overflow.
    Basis wide_finite_basis(const Basis &generators, bool lex = true) const;
    // A Groebner basis gives the ideal normal form. For a single divisor,
    // the optional output collects the ordinary division quotient.
    Poly remainder(Poly f, const Basis &basis, Poly *single_divisor_quotient = nullptr) const;
    bool empty(const Basis &equations) const;
    bool radical_contains(const Basis &equations, const Poly &f) const;
    Basis intersect(const Basis &, const Basis &) const;
    // Test whether the complement of the centre is schematically dense in V(ideal).
    bool dense_complement(const Basis &ideal, const Basis &centre) const;
    Basis saturate(const Basis &equations, const Poly &by) const;
    // Express total/by in this affine domain, if it is regular here.
    std::optional<Poly> quotient(const Basis &relations, const Poly &total, const Poly &by) const;
    bool squarefree(const Poly &f) const;
    // Factor proposals for crossing and shear witnesses, up to scalar units.
    std::optional<std::vector<std::pair<Poly, mpz_class>>> factors(const Poly &f) const;
    // Extend with a fresh variable at the front for lexicographic elimination.
    AffineRing extend(const std::string &hint) const;
};
Poly lift(const Poly &f);
Basis lifted(const Basis &fs);
} // namespace atlas::prime
