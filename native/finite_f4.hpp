// One exact F4 matrix over a small finite field, with columns in descending
// monomial order. Targets are S-polynomials with their leading terms
// already cancelled. The old reducer block is triangular by construction.
#pragma once
#include "small_finite_field.hpp"
#include "packed_exponents.hpp"

namespace atlas::prime::finite_f4 {
using Word = packed_exponents::Word;
using Scalar = SmallFiniteField::Scalar;
using Term = std::pair<Word, Scalar>;
using Row = std::vector<Term>;
struct PackedLimit {};
struct ExponentOverflow : PackedLimit {};
struct WorkLimit : PackedLimit {};

// Basis rows are monic with the leading term first. Prefer a short tail when
// symbolic fill is the limiting cost, or take the first divisor for small rows.
inline size_t find_reducer(const std::vector<Row> &basis, Word m, bool shortest) {
    size_t i = basis.size();
    for (size_t r = 0; r < basis.size(); ++r)
        if ((i == basis.size() || basis[r].size() < basis[i].size()) &&
            packed_exponents::divides(basis[r].front().first, m)) {
            i = r;
            if (!shortest || basis[i].size() == 1)
                break;
        }
    return i;
}
// The packed value itself is a lex key. In graded reverse lex, ties are
// decided by the last coordinate where the exponent vectors differ.
struct Order {
    bool graded = false;
    static unsigned degree(Word m) {
        constexpr Word lanes = 0x00ff00ff00ff00ffULL;
        Word sums = (m & lanes) + ((m >> 8) & lanes);
        return (sums * 0x0001000100010001ULL) >> 48;
    }
    bool less(Word a, Word b) const {
        if (!graded || a == b)
            return a < b;
        unsigned da = degree(a), db = degree(b);
        if (da != db)
            return da < db;
        unsigned shift = __builtin_ctzll(a ^ b) & ~7u;
        return ((a >> shift) & 127) > ((b >> shift) & 127);
    }
};
struct Stats {
    size_t batches = 0, pairs = 0, columns = 0, residual_matrices = 0, completed_bases = 0;
    size_t order_changes = 0;
};
extern thread_local Stats stats;
// Basis rows have decreasing powers. Target terms may be in any order.
// Output rows and their pivots are in decreasing monomial order.
// An oversized symbolic matrix declines before changing the basis.
std::optional<std::vector<Row>> reduce(const SmallFiniteField &k, const std::vector<Row> &basis,
                                       const std::vector<Row> &targets, Order order, bool shortest_pivot, bool probe);
}
