// A K-matrix as blocks over its prime field. Row space over K is represented
// by including f, a*f, ..., a^(d-1)*f over F_p. In the RREF every K pivot
// is a full d-column identity block. Its first row decodes to the monic K row.
#pragma once
#include "small_finite_field.hpp"
#include "device_matrix.hpp"

namespace atlas::prime {
class SmallFieldMatrix {
    const SmallFiniteField &k;
    const unsigned degree;
    nmod_mat_t entries;
public:
    SmallFieldMatrix(const SmallFiniteField &field, size_t rows, size_t cols, bool prime_entries = false)
        : k(field), degree(prime_entries ? 1 : k.degree) {
        nmod_mat_init(entries, rows * degree, cols * degree, k.characteristic);
    }
    ~SmallFieldMatrix() { nmod_mat_clear(entries); }
    SmallFieldMatrix(const SmallFieldMatrix &) = delete;

    void set(size_t row, size_t col, SmallFiniteField::Scalar code) {
        if (degree == 1) {
            nmod_mat_entry(entries, row, col) = code;
            return;
        }
        unsigned power = 1;
        for (unsigned i = 0; i < degree; ++i, power *= k.characteristic) {
            unsigned c = k.mul(power, code);
            for (unsigned j = 0; j < degree; ++j, c /= k.characteristic)
                nmod_mat_entry(entries, row * degree + i, col * degree + j) = c % k.characteristic;
        }
    }
    size_t rref() { return modular::rref(entries) / degree; }
    SmallFiniteField::Scalar get(size_t row, size_t col) const {
        unsigned code = 0;
        for (unsigned j = degree; j-- > 0;)
            code = code * k.characteristic + nmod_mat_entry(entries, row * degree, col * degree + j);
        return code;
    }
};
}
