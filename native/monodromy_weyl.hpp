#pragma once

#include "rational_sparse_json.hpp"
#include <memory>

namespace atlas::monodromy_weyl {

bool is_unit(const sparse_json::Terms& f, const sparse_json::Row& point);

// Reuse the Briançon–Maisonobe annihilator of f^s across root queries.
class Annihilator {
public:
    Annihilator(const sparse_json::Terms& f, std::size_t width);
    ~Annihilator();
    bool local_root(const mpq_class& alpha) const;
    // Both operations use the reduced ideal Ann(f^s) + (f, partial f).
    // The caller restores the universal factor at a zero of f.
    sparse_json::Terms global_reduced_polynomial() const;
    // A positive bound caps the returned order, e.g. for presence alone.
    mpz_class local_reduced_multiplicity(const mpq_class& alpha, const sparse_json::Row& point,
                                         const mpz_class& bound = 0) const;

private:
    struct Data;
    std::unique_ptr<Data> data;
};

} // namespace atlas::monodromy_weyl
