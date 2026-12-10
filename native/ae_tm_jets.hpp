#pragma once

// Exact jet linear algebra for the ThomMather (TM) A_e-codimension methods.
//
// The TM methods (native/ae_tm_filt.cpp, and later ones built on the same
// scaffolding) work in theta(f)/m^D theta(f) = (O_n/m^D)^p, a finite
// dimensional vector space over QQ. This header gives them a common kernel:
//
//   MonomialIndex  the monomials of degree < D in n variables, numbered by
//                  degree and, within a degree, lexicographically (x_1 first).
//                  This is a monomial order, so multiplying by a monomial
//                  keeps the terms of a row sorted. A vector x^a e_j of
//                  theta(f) has column a*p + j, so columns are sorted by
//                  degree: the lowest column of a row is a term of least
//                  degree, as for a local degree ordering (Singular's ds, C).
//   Row            a sparse vector, terms sorted by column, exact fmpq values.
//   Accumulator    a dense scratch vector for sums of many sparse rows.
//   Echelon        a semi-echelon form whose pivot is the lowest column of a
//                  row. Its non-pivot columns are the standard monomials of
//                  the row span for the local degree ordering above; after
//                  make_reduced() remainder() is the normal form with respect
//                  to the span, supported on non-pivot columns.
//
// These mirror the private jet classes of native/ae_codimension.cpp, which
// live in an anonymous namespace there; they are separate so that the TM
// methods cannot change the behaviour of ae_codimension.

#include "local_basis.hpp"

#include <flint/fmpq.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace atlas::local::tm {

using Index = uint32_t;
constexpr Index missing = std::numeric_limits<Index>::max();

// An exact rational; FLINT keeps small values inline.
struct Q {
    fmpq_t v;
    Q() noexcept { fmpq_init(v); }
    explicit Q(const mpq_class& q) { fmpq_init(v); fmpq_set_mpq(v, q.get_mpq_t()); }
    Q(const Q& other) { fmpq_init(v); fmpq_set(v, other.v); }
    Q(Q&& other) noexcept { *v = *other.v; fmpq_init(other.v); }
    Q& operator=(Q other) noexcept { fmpq_swap(v, other.v); return *this; }
    ~Q() { fmpq_clear(v); }
    bool zero() const { return fmpq_is_zero(v); }
};

struct Term {
    Index col;
    Q value;
};
using Row = std::vector<Term>;

// A computation exceeded a size limit of the caller (reported as "no answer").
struct SizeLimit : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class MonomialIndex {
    unsigned n_, cutoff_;
    std::vector<uint16_t> exps_;
    std::vector<uint16_t> degree_;
    std::vector<std::vector<uint64_t>> binom_;  // binom_[a][b] = C(a,b), b <= n
    std::vector<uint64_t> offset_;              // number of monomials of degree < d

    uint64_t choose(unsigned a, unsigned b) const { return b > a ? 0 : binom_[a][b]; }

public:
    // All monomials of degree < cutoff. Refuses more than max_size of them.
    MonomialIndex(unsigned n, unsigned cutoff, size_t max_size) : n_(n), cutoff_(cutoff) {
        if (n == 0) throw std::invalid_argument("A map germ needs a source coordinate.");
        if (n > 64) throw SizeLimit("more than 64 source coordinates");
        if (cutoff > 60000) throw SizeLimit("jet degree too large");
        binom_.assign(cutoff + n + 1, std::vector<uint64_t>(n + 1, 0));
        for (unsigned a = 0; a < binom_.size(); ++a) {
            binom_[a][0] = 1;
            for (unsigned b = 1; b <= std::min(a, n); ++b) {
                const uint64_t s = binom_[a-1][b-1] + (b <= a-1 ? binom_[a-1][b] : 0);
                binom_[a][b] = std::min<uint64_t>(s, uint64_t(1) << 62);
            }
        }
        offset_.resize(cutoff + 1);
        for (unsigned d = 0; d <= cutoff; ++d) offset_[d] = d == 0 ? 0 : choose(d - 1 + n, n);
        const uint64_t total = offset_[cutoff];
        if (total > max_size) throw SizeLimit("too many monomials in the jet space");
        exps_.reserve(total * n);
        degree_.reserve(total);
        std::vector<uint16_t> e(n);
        // Degree by degree, x_1 exponent decreasing (lexicographic order).
        for (unsigned d = 0; d < cutoff; ++d) {
            std::fill(e.begin(), e.end(), 0);
            e[0] = d;
            while (true) {
                exps_.insert(exps_.end(), e.begin(), e.end());
                degree_.push_back(d);
                // next composition of d in lex-decreasing order
                if (n == 1) break;
                int i = n - 2;
                while (i >= 0 && e[i] == 0) --i;
                if (i < 0) break;
                --e[i];
                unsigned tail = 1;
                for (unsigned j = i + 1; j < n; ++j) { tail += e[j]; e[j] = 0; }
                e[i+1] = tail;
            }
        }
    }

    unsigned width() const { return n_; }
    unsigned cutoff() const { return cutoff_; }
    size_t size() const { return degree_.size(); }
    unsigned degree(Index m) const { return degree_[m]; }
    const uint16_t* exponents(Index m) const { return exps_.data() + size_t(m) * n_; }
    // Number of monomials of degree < d (d <= cutoff).
    size_t below(unsigned d) const { return offset_[std::min(d, cutoff_)]; }

    // The number of the monomial with these exponents, missing if its degree
    // reaches the cutoff.
    Index rank(const unsigned* e) const {
        unsigned d = 0;
        for (unsigned i = 0; i < n_; ++i) d += e[i];
        if (d >= cutoff_) return missing;
        uint64_t r = offset_[d];
        unsigned tail = d;
        for (unsigned i = 0; i + 1 < n_; ++i) {
            tail -= e[i];
            r += choose(tail + n_ - i - 2, n_ - i - 1);
        }
        return static_cast<Index>(r);
    }

    Index product(Index a, Index b) const {
        if (degree_[a] + degree_[b] >= cutoff_) return missing;
        unsigned e[64];
        const uint16_t* x = exponents(a);
        const uint16_t* y = exponents(b);
        for (unsigned i = 0; i < n_; ++i) e[i] = unsigned(x[i]) + y[i];
        return rank(e);
    }

    Index shift(Index a, unsigned axis) const {
        if (degree_[a] + 1 >= cutoff_) return missing;
        unsigned e[64];
        const uint16_t* x = exponents(a);
        for (unsigned i = 0; i < n_; ++i) e[i] = x[i];
        ++e[axis];
        return rank(e);
    }

    Index id(const Powers& powers) const {
        unsigned e[64];
        mpz_class d = 0;
        for (unsigned i = 0; i < n_; ++i) d += powers[i];
        if (d >= cutoff_) return missing;
        for (unsigned i = 0; i < n_; ++i) e[i] = powers[i].get_ui();
        return rank(e);
    }
};

// A dense vector of rationals with a list of touched coordinates, for sums of
// many sparse rows. take() returns the nonzero entries sorted and clears it.
class Accumulator {
    std::vector<Q> value_;
    std::vector<char> used_;
    std::vector<Index> touched_;
public:
    explicit Accumulator(size_t width) : value_(width), used_(width, 0) {}
    void add(Index col, const fmpq_t c) {
        if (!used_[col]) { used_[col] = 1; touched_.push_back(col); }
        fmpq_add(value_[col].v, value_[col].v, c);
    }
    void addmul(Index col, const fmpq_t a, const fmpq_t b) {
        if (!used_[col]) { used_[col] = 1; touched_.push_back(col); }
        fmpq_addmul(value_[col].v, a, b);
    }
    void submul(Index col, const fmpq_t a, const fmpq_t b) {
        if (!used_[col]) { used_[col] = 1; touched_.push_back(col); }
        fmpq_submul(value_[col].v, a, b);
    }
    Row take() {
        std::sort(touched_.begin(), touched_.end());
        Row row;
        row.reserve(touched_.size());
        for (Index c : touched_) {
            used_[c] = 0;
            if (!value_[c].zero()) {
                row.push_back({c, Q()});
                fmpq_swap(row.back().value.v, value_[c].v);
                fmpq_zero(value_[c].v);
            }
        }
        touched_.clear();
        return row;
    }
};

// Truncated product of two polynomials given as rows over a MonomialIndex.
inline Row multiply(const Row& a, const Row& b, const MonomialIndex& mons, Accumulator& acc) {
    for (const auto& s : a)
        for (const auto& t : b) {
            const Index m = mons.product(s.col, t.col);
            if (m != missing) acc.addmul(m, s.value.v, t.value.v);
        }
    return acc.take();
}

// Semi-echelon form, pivot = lowest column of a row, pivot rows monic.
class Echelon {
    std::vector<Row> rows_;
    std::vector<Index> pivots_;
    Row scratch_;
    bool reduced_ = false;

    // r := r - r[at].value * basis, keeping only the terms after position at.
    void reduce_at(Row& r, size_t at, const Row& basis) {
        scratch_.clear();
        if (basis.size() == 1) {
            for (size_t i = at + 1; i < r.size(); ++i) scratch_.push_back(std::move(r[i]));
            r.swap(scratch_);
            return;
        }
        const Q lc = std::move(r[at].value);
        scratch_.reserve(r.size() - at - 1 + basis.size() - 1);
        size_t i = at + 1, j = 1;
        while (i < r.size() || j < basis.size()) {
            if (j == basis.size() || (i < r.size() && r[i].col < basis[j].col)) {
                scratch_.push_back(std::move(r[i++]));
                continue;
            }
            if (i < r.size() && r[i].col == basis[j].col) {
                fmpq_submul(r[i].value.v, lc.v, basis[j].value.v);
                if (!r[i].value.zero()) scratch_.push_back(std::move(r[i]));
                ++i;
            } else {
                Term t{basis[j].col, Q()};
                fmpq_mul(t.value.v, lc.v, basis[j].value.v);
                fmpq_neg(t.value.v, t.value.v);
                scratch_.push_back(std::move(t));
            }
            ++j;
        }
        r.swap(scratch_);
    }

public:
    explicit Echelon(size_t width) : rows_(width) {}
    size_t width() const { return rows_.size(); }
    size_t rank() const { return pivots_.size(); }
    bool is_pivot(Index c) const { return !rows_[c].empty(); }
    const Row& row(Index pivot) const { return rows_[pivot]; }
    const std::vector<Index>& pivots() const { return pivots_; }

    // Whether the row was independent of the rows already present.
    bool insert(Row r) {
        while (!r.empty()) {
            const Index p = r.front().col;
            if (rows_[p].empty()) {
                if (!fmpq_is_one(r.front().value.v)) {
                    const Q lc = r.front().value;
                    for (auto& t : r) fmpq_div(t.value.v, t.value.v, lc.v);
                }
                rows_[p] = std::move(r);
                pivots_.push_back(p);
                reduced_ = false;
                return true;
            }
            reduce_at(r, 0, rows_[p]);
        }
        return false;
    }

    // Back substitution: every pivot row becomes zero on the other pivot
    // columns (reduced row echelon form).
    void make_reduced(Accumulator& acc) {
        std::vector<Index> order = pivots_;
        std::sort(order.begin(), order.end(), std::greater<Index>());
        for (Index p : order) {
            Row& r = rows_[p];
            bool clean = true;
            for (size_t i = 1; i < r.size(); ++i) if (!rows_[r[i].col].empty()) { clean = false; break; }
            if (clean) continue;
            for (size_t i = 1; i < r.size(); ++i) {
                const Row& b = rows_[r[i].col];
                if (b.empty()) { acc.add(r[i].col, r[i].value.v); continue; }
                for (size_t k = 1; k < b.size(); ++k) acc.submul(b[k].col, r[i].value.v, b[k].value.v);
            }
            Row tail = acc.take();
            Row out;
            out.reserve(tail.size() + 1);
            out.push_back(std::move(r.front()));
            for (auto& t : tail) out.push_back(std::move(t));
            r.swap(out);
        }
        reduced_ = true;
    }

    // The normal form of r modulo the row span, on non-pivot columns.
    // Requires make_reduced().
    Row remainder(const Row& r, Accumulator& acc) const {
        if (!reduced_) throw std::logic_error("remainder needs a reduced echelon form");
        for (const auto& t : r) {
            const Row& b = rows_[t.col];
            if (b.empty()) { acc.add(t.col, t.value.v); continue; }
            for (size_t k = 1; k < b.size(); ++k) acc.submul(b[k].col, t.value.v, b[k].value.v);
        }
        return acc.take();
    }

    // The least degree k such that every column of degree >= k (column c has
    // degree degree_of(c)) is a pivot; columns are sorted by degree.
    template <class DegreeOf>
    unsigned first_full_degree(DegreeOf degree_of) const {
        for (size_t c = rows_.size(); c > 0; --c)
            if (rows_[c-1].empty()) return degree_of(Index(c-1)) + 1;
        return 0;
    }
};

// Integer rows for fraction-free elimination: every stored row is primitive
// (content 1) with a positive leading coefficient, as Singular keeps the
// polynomials of interred. Only the row span and the pivot columns matter.
struct Z {
    fmpz_t v;
    Z() noexcept { fmpz_init(v); }
    Z(const Z& other) { fmpz_init(v); fmpz_set(v, other.v); }
    Z(Z&& other) noexcept { *v = *other.v; fmpz_init(other.v); }
    Z& operator=(Z other) noexcept { fmpz_swap(v, other.v); return *this; }
    ~Z() { fmpz_clear(v); }
};
struct ZTerm {
    Index col;
    Z value;
};
using ZRow = std::vector<ZTerm>;

// Divide by the content and make the leading coefficient positive.
inline void make_primitive(ZRow& r) {
    if (r.empty()) return;
    Z g;
    for (const auto& t : r) {
        fmpz_gcd(g.v, g.v, t.value.v);
        if (fmpz_is_one(g.v)) break;
    }
    if (fmpz_sgn(r.front().value.v) < 0) fmpz_neg(g.v, g.v);
    if (!fmpz_is_one(g.v))
        for (auto& t : r) fmpz_divexact(t.value.v, t.value.v, g.v);
}

// A rational row as a primitive integer row spanning the same line.
inline ZRow integer_row(const Row& r) {
    ZRow out;
    out.reserve(r.size());
    Z den;
    fmpz_one(den.v);
    for (const auto& t : r) fmpz_lcm(den.v, den.v, fmpq_denref(t.value.v));
    for (const auto& t : r) {
        ZTerm z{t.col, Z()};
        fmpz_divexact(z.value.v, den.v, fmpq_denref(t.value.v));
        fmpz_mul(z.value.v, z.value.v, fmpq_numref(t.value.v));
        out.push_back(std::move(z));
    }
    make_primitive(out);
    return out;
}

// Semi-echelon form over ZZ (fraction free), pivot = lowest column.
class ZEchelon {
    std::vector<ZRow> rows_;
    size_t rank_ = 0;
    ZRow scratch_;
    Z a_, b_, g_;

    // r := (lc(b)/g) r - (lc(r)/g) b without the leading term, then primitive.
    void reduce_lead(ZRow& r, const ZRow& basis) {
        scratch_.clear();
        fmpz_gcd(g_.v, r.front().value.v, basis.front().value.v);
        fmpz_divexact(a_.v, basis.front().value.v, g_.v);  // multiplier of r
        fmpz_divexact(b_.v, r.front().value.v, g_.v);      // multiplier of basis
        const bool unit = fmpz_is_one(a_.v);
        scratch_.reserve(r.size() + basis.size());
        size_t i = 1, j = 1;
        while (i < r.size() || j < basis.size()) {
            if (j == basis.size() || (i < r.size() && r[i].col < basis[j].col)) {
                if (!unit) fmpz_mul(r[i].value.v, r[i].value.v, a_.v);
                scratch_.push_back(std::move(r[i++]));
                continue;
            }
            if (i < r.size() && r[i].col == basis[j].col) {
                if (!unit) fmpz_mul(r[i].value.v, r[i].value.v, a_.v);
                fmpz_submul(r[i].value.v, b_.v, basis[j].value.v);
                if (!fmpz_is_zero(r[i].value.v)) scratch_.push_back(std::move(r[i]));
                ++i;
            } else {
                ZTerm t{basis[j].col, Z()};
                fmpz_mul(t.value.v, b_.v, basis[j].value.v);
                fmpz_neg(t.value.v, t.value.v);
                scratch_.push_back(std::move(t));
            }
            ++j;
        }
        r.swap(scratch_);
        if (!unit) make_primitive(r);
    }

public:
    explicit ZEchelon(size_t width) : rows_(width) {}
    size_t rank() const { return rank_; }
    bool is_pivot(Index c) const { return !rows_[c].empty(); }

    bool insert(ZRow r) {
        while (!r.empty()) {
            const Index p = r.front().col;
            if (rows_[p].empty()) {
                make_primitive(r);
                rows_[p] = std::move(r);
                ++rank_;
                return true;
            }
            reduce_lead(r, rows_[p]);
        }
        return false;
    }
};

}  // namespace atlas::local::tm
