#pragma once

// Private copy of native/jet_module.hpp for the TM Filt method
// (ae_tm_filt.cpp), in its own namespace so that ae_codimension is unchanged.
// Only the size limits differ: the Filt passes reach jet degrees (150 and
// more in two variables) far above the 10000 columns of Atlas's own jets.
// Sparse modules in a total-degree truncated polynomial ring. The same
// standard basis construction works in characteristic zero and modulo p.
#include "local_basis.hpp"
#include <flint/fmpq.h>
#include <flint/nmod.h>
#include <flint/ulong_extras.h>
#include <algorithm>
#include <limits>

namespace atlas::local::tm_filt_kernel {

// A p-vector of source jets in total-degree order, with position m*p+j.
using Index = unsigned;
using Exponent = std::vector<unsigned>;

// An exact rational. FLINT keeps a small numerator and denominator inside
// the words themselves, so the short coefficients of jet rows need neither
// allocation nor multiprecision gcds.
struct Rational {
    fmpq_t v;
    Rational() noexcept { fmpq_init(v); }
    explicit Rational(const mpq_class& q) { fmpq_init(v); fmpq_set_mpq(v, q.get_mpq_t()); }
    Rational(const Rational& other) { fmpq_init(v); fmpq_set(v, other.v); }
    Rational(Rational&& other) noexcept { *v = *other.v; fmpq_init(other.v); }
    Rational& operator=(Rational other) noexcept { fmpq_swap(v, other.v); return *this; }
    ~Rational() { fmpq_clear(v); }
};

// A residue modulo the screening prime of the calling thread. The screen
// repeats the jet closures without coefficient growth; see screened().
inline thread_local nmod_t screen_modulus;
struct Residue {
    ulong v = 0;
};

// A coefficient denominator vanishes modulo the screening prime.
struct UnluckyPrime {};

// The field operations of the exact and the screening jets.
inline void assign(Rational& a, const mpq_class& q) { fmpq_set_mpq(a.v, q.get_mpq_t()); }
inline void assign(Residue& a, const mpq_class& q) {
    const ulong p = screen_modulus.n;
    const ulong den = mpz_fdiv_ui(q.get_den_mpz_t(), p);
    if (den == 0) throw UnluckyPrime{};
    a.v = nmod_mul(mpz_fdiv_ui(q.get_num_mpz_t(), p), n_invmod(den, p), screen_modulus);
}
inline bool is_zero(const Rational& a) { return fmpq_is_zero(a.v); }
inline bool is_zero(const Residue& a) { return a.v == 0; }
inline size_t bits(const Rational& a) { return fmpz_bits(fmpq_numref(a.v)) + fmpz_bits(fmpq_denref(a.v)); }
inline void set_one(Rational& a) { fmpq_one(a.v); }
inline void set_one(Residue& a) { a.v = 1; }
inline void add_to(Rational& r, const Rational& a) { fmpq_add(r.v, r.v, a.v); }
inline void add_to(Residue& r, const Residue& a) { r.v = nmod_add(r.v, a.v, screen_modulus); }
inline void set_product(Rational& r, const Rational& a, const Rational& b) { fmpq_mul(r.v, a.v, b.v); }
inline void set_product(Residue& r, const Residue& a, const Residue& b) { r.v = nmod_mul(a.v, b.v, screen_modulus); }
// r = r - a*b and r = -a*b.
inline void sub_product(Rational& r, const Rational& a, const Rational& b) { fmpq_submul(r.v, a.v, b.v); }
inline void sub_product(Residue& r, const Residue& a, const Residue& b) {
    r.v = nmod_sub(r.v, nmod_mul(a.v, b.v, screen_modulus), screen_modulus);
}
inline void set_negated_product(Rational& r, const Rational& a, const Rational& b) {
    fmpq_mul(r.v, a.v, b.v);
    fmpq_neg(r.v, r.v);
}
inline void set_negated_product(Residue& r, const Residue& a, const Residue& b) {
    r.v = nmod_neg(nmod_mul(a.v, b.v, screen_modulus), screen_modulus);
}

// The nonzero coefficients of a row in increasing column order.
template <class F>
struct Term {
    Index col;
    F value;
};
template <class F>
using Row = std::vector<Term<F>>;

template <class F>
inline void sort_columns(Row<F>& row) {
    std::sort(row.begin(), row.end(), [](const Term<F>& a, const Term<F>& b) { return a.col < b.col; });
}

// Add the terms of equal columns and drop zero sums.
template <class F>
Row<F> collect(Row<F> terms) {
    sort_columns(terms);
    Row<F> row;
    row.reserve(terms.size());
    for (auto& term : terms) {
        if (!row.empty() && row.back().col == term.col) {
            add_to(row.back().value, term.value);
            if (is_zero(row.back().value)) row.pop_back();
        } else {
            row.push_back(std::move(term));
        }
    }
    return row;
}

// Divide a row by its leading coefficient.
inline void make_monic(Row<Rational>& row) {
    const Rational lc = row.front().value;
    if (!fmpq_is_one(lc.v))
        for (auto& term : row) fmpq_div(term.value.v, term.value.v, lc.v);
}
inline void make_monic(Row<Residue>& row) {
    const ulong inverse = n_invmod(row.front().value.v, screen_modulus.n);
    if (inverse != 1)
        for (auto& term : row) term.value.v = nmod_mul(term.value.v, inverse, screen_modulus);
}
constexpr Index missing = std::numeric_limits<Index>::max();

struct JetLimit {};
struct Budget {
    static constexpr size_t max_columns = 4000000;
    size_t steps = 4000000000;
    void use(size_t count) {
        if (count > steps) throw JetLimit{};
        steps -= count;
    }
};

class Monomials {
    std::map<Exponent, Index> ids_;
    std::vector<Index> parent_, axis_, next_;
public:
    const Index width, cutoff;
    std::vector<Index> degree;

    Monomials(Index n, Index d, Index components) : width(n), cutoff(d) {
        // Each monomial has one construction by appending variables in sorted order.
        // The binomial count is checked before constructing any exponent vectors.
        size_t count = 1;
        for (Index k = 1; k <= d; ++k) {
            count = count * (static_cast<size_t>(n) + k) / k;
            if (count > Budget::max_columns / components || count > 4000000 / n)
                throw JetLimit{};
        }
        // In one or two variables the graded lex index is explicit.
        // For x^a y^b it is triangular(a+b)+b.
        if (n <= 2) {
            degree.reserve(count);
            for (Index k = 0; k <= d; ++k)
                degree.insert(degree.end(),n == 1 ? 1 : k+1,k);
            return;
        }
        std::vector<Exponent> powers;
        powers.reserve(count);
        powers.emplace_back(n);
        degree.push_back(0);
        parent_.push_back(0);
        axis_.push_back(0);
        for (size_t m = 0; m < powers.size() && degree[m] < d; ++m) {
            for (Index axis = axis_[m]; axis < n; ++axis) {
                powers.push_back(powers[m]);
                ++powers.back()[axis];
                degree.push_back(degree[m] + 1);
                parent_.push_back(m);
                axis_.push_back(axis);
            }
        }
        for (Index m = 0; m < powers.size(); ++m) ids_.emplace(powers[m],m);
        next_.resize((std::lower_bound(degree.begin(),degree.end(),d) - degree.begin()) * n);
        for (Index m = 0; degree[m] < d; ++m) {
            for (Index axis = 0; axis < n; ++axis) {
                ++powers[m][axis];
                next_[m*n+axis] = ids_.at(powers[m]);
                --powers[m][axis];
            }
        }
    }

    Index id(const Powers& powers) const {
        if (width <= 2) {
            if (powers[0] > cutoff) return missing;
            const Index a = powers[0].get_ui();
            if (width == 1) return a;
            if (powers[1] > cutoff-a) return missing;
            const Index b = powers[1].get_ui();
            return (a+b)*(a+b+1)/2+b;
        }
        Exponent small;
        small.reserve(width);
        unsigned total = 0;
        for (const auto& exponent : powers) {
            if (exponent > cutoff - total) return missing;
            total += exponent.get_ui();
            small.push_back(exponent.get_ui());
        }
        return ids_.at(small);
    }

    // The exponent vector of monomial m.
    Exponent exponents(Index m) const {
        Exponent e(width);
        if (width == 1) { e[0] = m; return e; }
        if (width == 2) {
            const Index d = degree[m], b = m - d*(d+1)/2;
            e[0] = d-b;
            e[1] = b;
            return e;
        }
        for (; m; m = parent_[m]) ++e[axis_[m]];
        return e;
    }

    Index shift(Index m, Index axis) const {
        if (width == 1) return m+1;
        if (width == 2) return m+degree[m]+1+axis;
        return next_[m*width+axis];
    }

    // Return the two multipliers for a module critical pair. A common
    // multiple beyond the cutoff is already zero in the truncated ring.
    bool common_multiple(Index a, Index b, Index& left, Index& right) const {
        if (width == 1) {
            left = std::max(a,b)-a;
            right = std::max(a,b)-b;
            return true;
        }
        if (width == 2) {
            const Index i = degree[a], j = degree[b];
            const Index y = a-i*(i+1)/2, z = b-j*(j+1)/2;
            const Index d = std::max(i-y,j-z)+std::max(y,z);
            if (d > cutoff) return false;
            left = (d-i)*(d-i+1)/2+std::max(y,z)-y;
            right = (d-j)*(d-j+1)/2+std::max(y,z)-z;
            return true;
        }
        std::vector<int> delta(width);
        for (Index m = a; m; m = parent_[m]) --delta[axis_[m]];
        for (Index m = b; m; m = parent_[m]) ++delta[axis_[m]];
        left = right = 0;
        for (Index i = 0; i < width; ++i) {
            for (int k = 0; k < delta[i]; ++k) {
                if (degree[left]+degree[a] == cutoff) return false;
                left = shift(left,i);
            }
            for (int k = 0; k > delta[i]; --k) right = shift(right,i);
        }
        return true;
    }

    Index product(Index m, Index b) const {
        // Caller checks the total degree before multiplying.
        if (width == 1) return m+b;
        if (width == 2) return m+b+degree[m]*degree[b];
        while (b) {
            m = shift(m,axis_[b]);
            b = parent_[b];
        }
        return m;
    }
};

// Keep the normalized rows by smallest nonzero column. The derivative space
// below is common to both tangent spaces and stays stable under multiplication.
template <class F>
class Echelon {
    std::vector<Row<F>> rows_;
    Echelon* base_;
    // For a source module, store one recipe per leading multiple.
    // Only columns actually reduced against need a materialized row.
    struct Multiple { Index head = missing, factor = 0; };
    std::vector<Multiple> multiples_;
    const Monomials* mons_ = nullptr;
    Index components_ = 0;

    Row<F> shifted(Index head, Index factor) {
        Row<F> result;
        for (const auto& [col,c] : rows_[head]) {
            if (mons_->degree[col/components_]+mons_->degree[factor] > mons_->cutoff) break;
            budget_.use(1);
            result.push_back({mons_->product(col/components_,factor)*components_+col%components_,c});
        }
        return result;
    }

    bool own(Index col) const {
        return !rows_[col].empty() || (!multiples_.empty() && multiples_[col].head != missing);
    }
    Budget& budget_;
    Row<F> scratch_;
public:
    std::vector<Index> pivots;
    Echelon(size_t width, Budget& budget, Echelon* base = nullptr)
        : rows_(width), base_(base), budget_(budget) {}

    Echelon(const Echelon&) = delete;
    Echelon& operator=(const Echelon&) = delete;

    const Row<F>& row(Index pivot) {
        if (rows_[pivot].empty() && !multiples_.empty()) {
            const auto& m = multiples_[pivot];
            if (m.head != missing) rows_[pivot] = shifted(m.head,m.factor);
        }
        return rows_[pivot];
    }

    bool occupied(Index i) const { return own(i) || (base_ && base_->own(i)); }

    // Remove the coefficient of r[at] at a normalized pivot and keep only
    // the terms after it. Every other basis term follows the pivot column,
    // so a merge keeps the column order. Coordinate rows need no rational
    // multiplication.
    void reduce_pivot(Row<F>& r, size_t at, const Row<F>& basis) {
        scratch_.clear();
        if (basis.size() == 1) {
            for (size_t i = at+1; i < r.size(); ++i) scratch_.push_back(std::move(r[i]));
            r.swap(scratch_);
            return;
        }
        const F lc = std::move(r[at].value);
        budget_.use(basis.size());
        scratch_.reserve(r.size()-at-1+basis.size()-1);
        size_t i = at+1, j = 1;
        while (i < r.size() || j < basis.size()) {
            if (j == basis.size() || (i < r.size() && r[i].col < basis[j].col)) {
                scratch_.push_back(std::move(r[i++]));
                continue;
            }
            if (i < r.size() && r[i].col == basis[j].col) {
                sub_product(r[i].value, lc, basis[j].value);
                if (!is_zero(r[i].value)) scratch_.push_back(std::move(r[i]));
                ++i;
            } else {
                Term<F> term{basis[j].col, F()};
                set_negated_product(term.value, lc, basis[j].value);
                scratch_.push_back(std::move(term));
            }
            ++j;
        }
        r.swap(scratch_);
    }

    // Canonical representatives use only columns outside the Jacobian pivots.
    // They keep target products sparse on nonlinear coordinate changes.
    Row<F> remainder(Row<F> r) {
        Row<F> kept;
        // Terms before i have been kept or dropped. Reduction only adds
        // terms after the pivot column, which are not yet irreducible.
        for (size_t i = 0; i < r.size();) {
            const Row<F>& basis = row(r[i].col);
            if (basis.empty()) {
                kept.push_back(std::move(r[i++]));
            } else if (basis.size() == 1) {
                ++i;
            } else {
                reduce_pivot(r,i,basis);
                i = 0;
            }
        }
        return kept;
    }

    // Whether the row was independent of the basis.
    bool insert(Row<F> r) {
        while (!r.empty()) {
            const Index pivot = r.front().col;
            const Row<F>& basis = base_ && !own(pivot) ? base_->row(pivot) : row(pivot);
            if (basis.empty()) {
                make_monic(r);
                budget_.use(r.size());
                rows_[pivot] = std::move(r);
                pivots.push_back(pivot);
                return true;
            }
            reduce_pivot(r,0,basis);
        }
        return false;
    }

    // Call on an empty space without a base. The monomial table must
    // outlive this space. The input rows have increasing nonzero columns.
    // Standard basis of a submodule of (R/m^(D+1))^p. The order is
    // degree first, then lexicographic monomial, then position. Shifts
    // preserve that order. A new head covers its entire monomial cone.
    // Only same-position overlaps need an S-row. Truncation makes all
    // reductions terminate and kills the whole row if its head overflows.
    void standard_basis(const std::vector<Row<F>>& generators, const Monomials& mons, Index p) {
        mons_ = &mons;
        components_ = p;
        multiples_.resize(rows_.size());
        std::vector<Index> heads;
        auto add = [&](Row<F> r) {
            if (!insert(std::move(r))) return;
            const Index head = pivots.back();
            heads.push_back(head);
            const Index d = mons.degree[head/p];
            for (Index m = 1; m < mons.degree.size() && d+mons.degree[m] <= mons.cutoff; ++m) {
                budget_.use(1);
                const Index col = mons.product(head/p,m)*p+head%p;
                if (own(col)) continue;
                multiples_[col] = {head,m};
                pivots.push_back(col);
            }
        };
        for (const auto& r : generators) add(r);
        for (size_t j = 1; j < heads.size(); ++j) {
            // New heads appended by add() must also enter the pair loop.
            budget_.use(j);
            for (size_t i = 0; i < j; ++i) {
                const Index a = heads[i], b = heads[j];
                if (a%p != b%p) continue;
                Index left, right;
                if (!mons.common_multiple(a/p,b/p,left,right)) continue;
                auto pair = shifted(a,left);
                reduce_pivot(pair,0,shifted(b,right));
                add(std::move(pair));
            }
        }
    }

    void reset() {
        for (const auto pivot : pivots) rows_[pivot].clear();
        pivots.clear();
        multiples_.clear();
    }
};

} // namespace atlas::local::tm_filt_kernel
