#include "prime_witness_enumeration.hpp"

namespace atlas::prime {
// Square-shell pairing is a bijection N^2 -> N. Unpairing n-1 repeatedly
// gives every finite list; recursive uses encode arbitrary polynomials,
// finite generator lists and finite local parameter/multiplicity lists.
std::pair<mpz_class, mpz_class> unpair(const mpz_class &n) {
    mpz_class q;
    mpz_sqrt(q.get_mpz_t(), n.get_mpz_t());
    mpz_class d = n - q * q;
    if (d < q)
        return {d, q};
    return {q, d - q};
}
std::vector<mpz_class> natural_list(mpz_class n) {
    std::vector<mpz_class> out;
    while (n > 0) {
        auto [head, tail] = unpair(n - 1);
        out.push_back(head);
        n = std::move(tail);
    }
    return out;
}
Poly polynomial_number(const AffineRing &r, const mpz_class &code) {
    if (code == 0)
        return r.one();
    Poly f;
    for (const auto &term : natural_list(code - 1)) {
        auto [c, index] = unpair(term);
        Powers e;
        for (size_t j = 1; j < r.names.size(); ++j) {
            auto pair = unpair(index);
            e.push_back(pair.first);
            index = pair.second;
        }
        e.push_back(index);
        if (r.field) {
            const auto &q = r.extension ? r.extension->order : r.field->modulus();
            r.accumulate(f, e, mpz_class((c + 1) % q));
        } else {
            // Clearing denominators presents every rational ideal by integral generators.
            mpz_class magnitude = c / 2 + 1;
            r.accumulate(f, e, mpz_odd_p(c.get_mpz_t()) ? -magnitude : magnitude);
        }
    }
    return f;
}
CrossingPatch patch_number(const AffineRing &r, const mpz_class &code) {
    auto [open, other] = unpair(code);
    auto [strict, factors] = unpair(other);
    CrossingPatch p{polynomial_number(r, open), polynomial_number(r, strict), {}, {}};
    for (const auto &factor : natural_list(factors)) {
        auto [g, m] = unpair(factor);
        p.exceptional.push_back(polynomial_number(r, g));
        p.orders.push_back(m + 1);
    }
    return p;
}
} // namespace atlas::prime
