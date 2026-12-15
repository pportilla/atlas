#pragma once

#include "rational_sparse_json.hpp"
#include <memory>

namespace atlas::monodromy_weyl {

// Reuse the Briançon–Maisonobe annihilator of f^s across root queries.
class Annihilator {
public:
    Annihilator(const sparse_json::Terms& f, std::size_t width);
    // By default take the reduced quotient by f and its partials.
    // The second constructor replaces the partials by the given ideal.
    Annihilator(const sparse_json::Terms& f, std::size_t width,
                const std::vector<sparse_json::Terms>& ideal);
    ~Annihilator();
    const sparse_json::Terms& global_polynomial() const;
    // Scalar annihilator after killing the maximal ideal at the point.
    sparse_json::Terms point_polynomial(const sparse_json::Row& point, bool* symbols = nullptr) const;
    // The presence-only test may stop at the first positive order.
    mpz_class local_multiplicity(const mpq_class& alpha, const sparse_json::Row& point,
                                 bool presence_only = false) const;

    // Exact local orders for (f^power)^s from the unit-shift filtration.
    std::map<mpq_class, mpz_class> local_power_multiplicities(
        unsigned long power, const sparse_json::Row& point) const;
private:
    struct Data;
    std::unique_ptr<Data> data;
};

} // namespace atlas::monodromy_weyl
