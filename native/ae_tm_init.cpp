// The A_e-codimension of a map germ through a quasi-homogeneous initial part.
//
// Notation: f = (f_1..f_p) : (QQ^n,0) -> (QQ^p,0), R = QQ[[x]], B = QQ[[y]],
// theta = R^p, T(f) = df R^n + f^*(B^p) (constants included), N(f) =
// theta/T(f), codim f = dim N(f).
//
// 1. Weights. For positive integer source weights w let f0_j be the lowest
//    weighted part of f_j, of degree d_j > 0. Grade theta by
//    wt(x^a e_j) = |a|_w - d_j and let F_q be the closure of the span of the
//    x^a e_j of weight >= q. Then x^a d_i f lies in F_(|a|_w - w_i) with
//    leading form x^a d_i f0, and f^b e_j lies in F_(|b|_d - d_j) with leading
//    form f0^b e_j, so the weight-q piece of T(f0) consists of leading forms
//    of elements of T(f).
// 2. Tail. If N(f0)_q = 0 for every q > Q0, then F_(>Q0) lies in T(f): write
//    the lowest piece v_q of v in F_(>Q0) as a finite combination of the
//    generators of T(f0)_q, subtract the same combination of the generators
//    of T(f) and repeat. The source and target coefficients converge
//    formally because every weight is positive. Hence
//        codim f = dim theta/(T(f) + F_(>Q0)) = C - rank_QQ(A),
//    C the number of x^a e_j of weight <= Q0 and A the generators x^a d_i f
//    (|a|_w - w_i <= Q0) and f^b e_j (|b|_d - d_j <= Q0) truncated at Q0.
//    In particular codim f <= codim f0.
// 3. Q0. Atlas's own ae_codimension certifies codim f0 = V0 (f0 is
//    quasi-homogeneous, so its graded methods apply). The graded pieces
//    N(f0)_q are computed here as coranks of the weight-q blocks of the
//    generator matrix of f0, exactly. Once their partial sum reaches V0,
//    every later piece is zero: Q0 is the last nonzero weight. This needs no
//    contact order. A weight vector is usable only when Atlas proves f0 finite.
// 4. Ranks. rank_QQ(A) >= rank_p(A) for a prime not dividing the
//    coefficients of f, so U = min(V0, C - rank_p(A)) is an upper bound.
//    The exact value needs rank_QQ(A): a truncated module standard basis of
//    df R^n + F_(>Q0) (an R-module) in the order weight, then monomial, then
//    position, with the pivot at the smallest column (shifts by monomials
//    preserve this order and a column exists iff its weight is <= Q0), and
//    the span of the f^b e_j modulo it, closed under multiplication by the
//    f_j by extending only independent products.
// 5. Scalar form (p = n+1). If the signed maximal minors Delta_j of df0 have
//    grade two (no common factor, all vanishing at 0), the Hilbert-Burch
//    complex of f0 is exact, hence so is the one of f, and it is strict for
//    the filtrations: theta/df R^n ~ J = (Delta_j(f)) by e_j -> Delta_j,
//    weights shifted by s = sum d_j - sum w_i, and in(J) = J0. Then
//        codim f = dim J/(J cap R_(>Q1)) - rank_QQ{Delta_j f^b mod R_(>Q1)},
//    Q1 = Q0 + s, with dim J/(J cap R_(>Q1)) = sum_(q<=Q0) [dim theta_q -
//    sum_i H_R(q + w_i)]. No module standard basis is needed.
//
// 6. Lifted certificate (ATLAS_TM_INIT_CERT=lifted). t = largest weight of a
//    modular non-pivot, c = modular codimension, V = theta/F_(>t), T' the
//    image of T(f). dim V/T' <= codim f <= c, and T' is stable under each
//    f_l. Rational functionals u_i on V that vanish on the generators of T'
//    (checked exactly with integers) give dim V/T' >= rank_QQ{u_i o M_(f^b)}
//    >= its rank mod p; rank c proves codim f = c. The u_i are reduced dual
//    rows of the modular echelon at t, greedy generators under the target
//    ring, lifted by CRT and rational reconstruction over further primes.
//
// ATLAS_TM_INIT_FORM = vector (default) | scalar | both selects the rank
// calculation; scalar needs p = n+1 and grade two, otherwise vector is used.
// ATLAS_TM_INIT_CERT = prefix | lifted | auto (= prefix, the faster).

#include "ae_tm_init.hpp"
#include "ae_codimension.hpp"
#include "ae_tm_filt_kernel.hpp"
#include "ae_tm_jets.hpp"
#include "device_matrix.hpp"
#include "device_rational.hpp"
#include "local_dimension.hpp"
#include "local_monomial.hpp"
#include "primary_decomposition.hpp"

#include <flint/fmpz_mpoly.h>
#include <flint/nmod_mat.h>
#include <flint/ulong_extras.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <thread>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace atlas::local {
namespace {

// Default of ATLAS_TM_INIT_CERT=auto (see native/map-germ-algorithms.md).
constexpr bool AUTO_LIFTED = false;

namespace K = tm_filt_kernel;
using K::Index;
using K::missing;
using K::Rational;
using K::Residue;
template <class F> using Row = K::Row<F>;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

size_t resident_bytes() {
#if defined(__APPLE__)
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
        return info.resident_size;
#endif
    return 0;
}

// A limit of this method: time, memory, steps or size. Never a wrong number.
struct InitLimit {
    std::string what;
};

struct Guard {
    size_t steps = size_t(40000000000ULL);
    Clock::time_point deadline;
    size_t max_resident = 0;
    size_t tick = 0;
    std::string stage;     // the calculation in progress, for the record
    size_t progress = 0;   // independent rows found so far in that stage
    void use(size_t k) {
        if (k > steps) throw InitLimit{"the step budget"};
        steps -= k;
        tick += k;
        if (tick >= (size_t(1) << 18)) {
            tick = 0;
            check();
        }
    }
    void check() const {
        if (Clock::now() > deadline) throw InitLimit{"the time limit"};
        if (max_resident && resident_bytes() > max_resident) throw InitLimit{"the memory limit"};
    }
};

// ---------------------------------------------------------------------------
// Weighted monomials and columns.

using Exps = std::vector<unsigned>;

struct ExpsHash {
    size_t operator()(const Exps& v) const {
        size_t h = 1469598103934665603ULL;
        for (auto x : v) h = (h ^ x) * 1099511628211ULL;
        return h;
    }
};

// All monomials of weight <= top, sorted by weight, then lexicographically
// (a monomial order), with the multiplication table by variables.
struct WMonomials {
    unsigned n;
    std::vector<int> w;
    int top;
    std::vector<unsigned> exps;
    std::vector<int> weight;
    std::vector<Index> next, parent, axis;
    std::vector<Index> first;  // first[t] = first monomial of weight >= t, t = 0..top+1
    std::unordered_map<Exps, Index, ExpsHash> ids;

    WMonomials(std::vector<int> weights, int top_weight, size_t max_count, Guard& guard)
        : n(static_cast<unsigned>(weights.size())), w(std::move(weights)), top(std::max(top_weight, 0)) {
        std::vector<Exps> all;
        Exps e(n);
        std::function<void(unsigned, int)> gen = [&](unsigned i, int left) {
            if (i == n) {
                if (all.size() >= max_count) throw InitLimit{"the number of monomials"};
                guard.use(1);
                all.push_back(e);
                return;
            }
            for (unsigned k = 0; static_cast<long>(k) * w[i] <= left; ++k) {
                e[i] = k;
                gen(i + 1, left - static_cast<int>(k) * w[i]);
            }
            e[i] = 0;
        };
        gen(0, top);
        std::vector<int> ws(all.size());
        for (size_t k = 0; k < all.size(); ++k) ws[k] = weight_of(all[k].data());
        std::vector<Index> order(all.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](Index a, Index b) {
            if (ws[a] != ws[b]) return ws[a] < ws[b];
            return all[a] > all[b];
        });
        const size_t size = all.size();
        exps.resize(size * n);
        weight.resize(size);
        ids.reserve(size * 2);
        for (size_t k = 0; k < size; ++k) {
            const Exps& a = all[order[k]];
            std::copy(a.begin(), a.end(), exps.begin() + k * n);
            weight[k] = ws[order[k]];
            ids.emplace(a, static_cast<Index>(k));
        }
        first.assign(top + 2, static_cast<Index>(size));
        for (size_t k = size; k > 0; --k) first[weight[k - 1]] = static_cast<Index>(k - 1);
        for (int t = top; t >= 0; --t) first[t] = std::min(first[t], first[t + 1]);
        next.assign(size * n, missing);
        parent.assign(size, 0);
        axis.assign(size, 0);
        for (size_t m = 0; m < size; ++m) {
            Exps a(exps.begin() + m * n, exps.begin() + (m + 1) * n);
            for (unsigned i = 0; i < n; ++i) {
                if (weight[m] + w[i] > top) continue;
                ++a[i];
                next[m * n + i] = ids.at(a);
                --a[i];
            }
            if (m) {
                unsigned i = 0;
                while (a[i] == 0) ++i;
                axis[m] = i;
                --a[i];
                parent[m] = ids.at(a);
            }
        }
    }

    int weight_of(const unsigned* a) const {
        int s = 0;
        for (unsigned i = 0; i < n; ++i) s += static_cast<int>(a[i]) * w[i];
        return s;
    }
    size_t size() const { return weight.size(); }
    const unsigned* exp(Index m) const { return &exps[size_t(m) * n]; }
    Index id(const Exps& e) const {
        auto it = ids.find(e);
        return it == ids.end() ? missing : it->second;
    }
    // Monomials of weight exactly t: [begin(t), begin(t+1)).
    Index begin(int t) const { return t < 0 ? 0 : t > top ? static_cast<Index>(size()) : first[t]; }
    Index end(int t) const { return t < 0 ? 0 : begin(t + 1); }
    Index product(Index m, Index b) const {
        while (b) {
            m = next[size_t(m) * n + axis[b]];
            if (m == missing) return missing;
            b = parent[b];
        }
        return m;
    }
};

// The columns x^a e_j with |a|_w - d_j <= Q, sorted by that weight, then
// monomial, then position: a module order compatible with monomial shifts.
struct WColumns {
    const WMonomials& M;
    unsigned p;
    std::vector<int> d;
    int Q;
    std::vector<Index> col_of, mono, comp;
    std::vector<int> cw;

    WColumns(const WMonomials& mons, std::vector<int> degrees, int cutoff, size_t max_columns)
        : M(mons), p(static_cast<unsigned>(degrees.size())), d(std::move(degrees)), Q(cutoff) {
        struct C { int w; Index m; unsigned j; };
        std::vector<C> cols;
        for (Index m = 0; m < M.size(); ++m)
            for (unsigned j = 0; j < p; ++j)
                if (M.weight[m] - d[j] <= Q) {
                    cols.push_back({M.weight[m] - d[j], m, j});
                    if (cols.size() > max_columns) throw InitLimit{"the number of columns"};
                }
        std::sort(cols.begin(), cols.end(), [](const C& a, const C& b) {
            if (a.w != b.w) return a.w < b.w;
            if (a.m != b.m) return a.m < b.m;
            return a.j < b.j;
        });
        col_of.assign(M.size() * p, missing);
        for (Index c = 0; c < cols.size(); ++c) {
            col_of[size_t(cols[c].m) * p + cols[c].j] = c;
            mono.push_back(cols[c].m);
            comp.push_back(cols[c].j);
            cw.push_back(cols[c].w);
        }
    }
    Index size() const { return static_cast<Index>(mono.size()); }
    Index column(Index m, unsigned j) const { return m == missing ? missing : col_of[size_t(m) * p + j]; }
    Index shift(Index col, Index b) const { return column(M.product(mono[col], b), comp[col]); }
    // Multipliers taking two columns of one position to their least common
    // multiple, false when that multiple has weight above Q (zero rows).
    bool common_multiple(Index a, Index b, Index& left, Index& right) const {
        const unsigned* ea = M.exp(mono[a]);
        const unsigned* eb = M.exp(mono[b]);
        Exps l(M.n), r(M.n);
        int weight = 0;
        for (unsigned i = 0; i < M.n; ++i) {
            const unsigned c = std::max(ea[i], eb[i]);
            l[i] = c - ea[i];
            r[i] = c - eb[i];
            weight += static_cast<int>(c) * M.w[i];
        }
        if (weight - d[comp[a]] > Q) return false;
        left = M.id(l);
        right = M.id(r);
        return left != missing && right != missing;
    }
};

// ---------------------------------------------------------------------------
// Sparse echelon forms (native/jet_module.hpp, with the weighted columns).

template <class F>
class WEchelon {
    std::vector<Row<F>> rows_;
    WEchelon* base_;
    Row<F> empty_;
    struct Multiple { Index head = missing, factor = 0; };
    std::vector<Multiple> multiples_;
    const WColumns* cols_ = nullptr;
    Guard& guard_;
    Row<F> scratch_;

    Row<F> shifted(Index head, Index factor) {
        Row<F> result;
        const int fw = cols_->M.weight[factor];
        for (const auto& t : rows_[head]) {
            if (cols_->cw[t.col] + fw > cols_->Q) break;
            guard_.use(1);
            result.push_back({cols_->shift(t.col, factor), t.value});
        }
        return result;
    }
    bool own(Index col) const {
        return !rows_[col].empty() || (!multiples_.empty() && multiples_[col].head != missing);
    }

public:
    std::vector<Index> pivots;
    WEchelon(size_t width, Guard& guard, WEchelon* base = nullptr) : rows_(width), base_(base), guard_(guard) {}
    WEchelon(const WEchelon&) = delete;
    WEchelon& operator=(const WEchelon&) = delete;

    const Row<F>& row(Index pivot) {
        if (rows_[pivot].empty() && !multiples_.empty()) {
            const auto& m = multiples_[pivot];
            if (m.head != missing) rows_[pivot] = shifted(m.head, m.factor);
        }
        return rows_[pivot];
    }
    bool occupied(Index i) const { return own(i) || (base_ && base_->own(i)); }

    void reduce_pivot(Row<F>& r, size_t at, const Row<F>& basis) {
        scratch_.clear();
        if (basis.size() == 1) {
            for (size_t i = at + 1; i < r.size(); ++i) scratch_.push_back(std::move(r[i]));
            r.swap(scratch_);
            return;
        }
        const F lc = std::move(r[at].value);
        guard_.use(basis.size() + r.size() - at);
        scratch_.reserve(r.size() - at - 1 + basis.size() - 1);
        size_t i = at + 1, j = 1;
        while (i < r.size() || j < basis.size()) {
            if (j == basis.size() || (i < r.size() && r[i].col < basis[j].col)) {
                scratch_.push_back(std::move(r[i++]));
                continue;
            }
            if (i < r.size() && r[i].col == basis[j].col) {
                K::sub_product(r[i].value, lc, basis[j].value);
                if (!K::is_zero(r[i].value)) scratch_.push_back(std::move(r[i]));
                ++i;
            } else {
                K::Term<F> term{basis[j].col, F()};
                K::set_negated_product(term.value, lc, basis[j].value);
                scratch_.push_back(std::move(term));
            }
            ++j;
        }
        r.swap(scratch_);
    }

    // The row whose pivot is col, here or in the base; empty if col is no pivot.
    const Row<F>& pivot_row(Index col) {
        if (own(col)) return row(col);
        if (base_ && base_->own(col)) return base_->row(col);
        return empty_;
    }
    // The normal form modulo the rows here and in the base: the
    // representative using only the columns that are pivots of neither.
    Row<F> normal_form(Row<F> r) {
        Row<F> kept;
        for (size_t i = 0; i < r.size();) {
            const Row<F>& basis = pivot_row(r[i].col);
            if (basis.empty()) {
                kept.push_back(std::move(r[i++]));
            } else if (basis.size() == 1) {
                ++i;
            } else {
                reduce_pivot(r, i, basis);
                i = 0;
            }
        }
        return kept;
    }

    // The representative using only columns outside the pivots.
    Row<F> remainder(Row<F> r) {
        Row<F> kept;
        for (size_t i = 0; i < r.size();) {
            const Row<F>& basis = row(r[i].col);
            if (basis.empty()) {
                kept.push_back(std::move(r[i++]));
            } else if (basis.size() == 1) {
                ++i;
            } else {
                reduce_pivot(r, i, basis);
                i = 0;
            }
        }
        return kept;
    }

    bool insert(Row<F> r) {
        while (!r.empty()) {
            const Index pivot = r.front().col;
            const Row<F>& basis = base_ && !own(pivot) ? base_->row(pivot) : row(pivot);
            if (basis.empty()) {
                K::make_monic(r);
                guard_.use(r.size());
                rows_[pivot] = std::move(r);
                pivots.push_back(pivot);
                return true;
            }
            reduce_pivot(r, 0, basis);
        }
        return false;
    }

    // Truncated standard basis of the R-module generated by the rows, modulo
    // the columns of weight > Q. A new head covers its whole cone of
    // multiples (recorded lazily); only same-position overlaps need S-rows.
    void standard_basis(const std::vector<Row<F>>& generators, const WColumns& cols) {
        cols_ = &cols;
        multiples_.resize(rows_.size());
        std::vector<Index> heads;
        auto add = [&](Row<F> r) {
            if (!insert(std::move(r))) return;
            const Index head = pivots.back();
            heads.push_back(head);
            const int hw = cols.cw[head];
            for (Index m = 1; m < cols.M.size() && hw + cols.M.weight[m] <= cols.Q; ++m) {
                guard_.use(1);
                const Index col = cols.shift(head, m);
                if (own(col)) continue;
                multiples_[col] = {head, m};
                pivots.push_back(col);
            }
        };
        for (const auto& r : generators) add(r);
        for (size_t j = 1; j < heads.size(); ++j) {
            guard_.use(j);
            for (size_t i = 0; i < j; ++i) {
                const Index a = heads[i], b = heads[j];
                if (cols.comp[a] != cols.comp[b]) continue;
                Index left, right;
                if (!cols.common_multiple(a, b, left, right)) continue;
                auto pair = shifted(a, left);
                reduce_pivot(pair, 0, shifted(b, right));
                add(std::move(pair));
            }
        }
    }
};

// Fraction-free semi-echelon over ZZ (tm::ZEchelon) with the guard.
class ZSpan {
    std::vector<tm::ZRow> rows_;
    size_t rank_ = 0;
    tm::ZRow scratch_;
    tm::Z a_, b_, g_;
    Guard& guard_;

    void reduce_lead(tm::ZRow& r, const tm::ZRow& basis) {
        scratch_.clear();
        guard_.use(r.size() + basis.size());
        fmpz_gcd(g_.v, r.front().value.v, basis.front().value.v);
        fmpz_divexact(a_.v, basis.front().value.v, g_.v);
        fmpz_divexact(b_.v, r.front().value.v, g_.v);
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
                tm::ZTerm t{basis[j].col, tm::Z()};
                fmpz_mul(t.value.v, b_.v, basis[j].value.v);
                fmpz_neg(t.value.v, t.value.v);
                scratch_.push_back(std::move(t));
            }
            ++j;
        }
        r.swap(scratch_);
        if (!unit) tm::make_primitive(r);
    }

public:
    ZSpan(size_t width, Guard& guard) : rows_(width), guard_(guard) {}
    size_t rank() const { return rank_; }
    bool insert(const Row<Rational>& q) {
        if (q.empty()) return false;
        tm::ZRow r;
        r.reserve(q.size());
        tm::Z den;
        fmpz_one(den.v);
        for (const auto& t : q) fmpz_lcm(den.v, den.v, fmpq_denref(t.value.v));
        for (const auto& t : q) {
            tm::ZTerm z{t.col, tm::Z()};
            fmpz_divexact(z.value.v, den.v, fmpq_denref(t.value.v));
            fmpz_mul(z.value.v, z.value.v, fmpq_numref(t.value.v));
            r.push_back(std::move(z));
        }
        tm::make_primitive(r);
        while (!r.empty()) {
            const Index p = r.front().col;
            if (rows_[p].empty()) {
                guard_.use(r.size());
                rows_[p] = std::move(r);
                ++rank_;
                return true;
            }
            reduce_lead(r, rows_[p]);
        }
        return false;
    }
};

// The span of a set of target products, over a prime or over QQ.
template <class F> struct Span;
template <> struct Span<Residue> {
    WEchelon<Residue> e;
    Span(size_t width, Guard& guard, WEchelon<Residue>* base) : e(width, guard, base) {}
    bool insert(const Row<Residue>& r) { return e.insert(r); }
    size_t rank() const { return e.pivots.size(); }
};
template <> struct Span<Rational> {
    ZSpan e;
    Span(size_t width, Guard& guard, WEchelon<Rational>*) : e(width, guard) {}
    bool insert(const Row<Rational>& r) { return e.insert(r); }
    size_t rank() const { return e.rank(); }
};

// ---------------------------------------------------------------------------
// Polynomials.

Exps small_exps(const Powers& e) {
    Exps out;
    out.reserve(e.size());
    for (const auto& x : e) {
        if (x < 0 || x > 1000000) throw std::invalid_argument("Exponents of the map must be below 10^6.");
        out.push_back(static_cast<unsigned>(x.get_ui()));
    }
    return out;
}

long weighted_degree(const Powers& e, const std::vector<int>& w) {
    long s = 0;
    for (size_t i = 0; i < w.size(); ++i) s += e[i].get_si() * w[i];
    return s;
}

Polynomial derivative(const Polynomial& f, size_t i) {
    Polynomial d;
    for (const auto& [e, c] : f) {
        if (e[i] == 0) continue;
        Powers lowered = e;
        --lowered[i];
        d[lowered] += c * e[i];
    }
    return d;
}

void add_signed(Polynomial& sum, const Polynomial& term, bool negative) {
    for (const auto& [e, c] : term) {
        auto& entry = sum[e];
        if (negative) entry -= c; else entry += c;
        if (entry == 0) sum.erase(e);
    }
}

Polynomial determinant(const std::vector<std::vector<Polynomial>>& M, const std::vector<size_t>& rows,
                       size_t first, const std::vector<size_t>& cols) {
    if (cols.size() == 1) return M[rows[first]][cols[0]];
    Polynomial result;
    for (size_t j = 0; j < cols.size(); ++j) {
        const auto& entry = M[rows[first]][cols[j]];
        if (entry.empty()) continue;
        std::vector<size_t> sub = cols;
        sub.erase(sub.begin() + j);
        const Polynomial minor = determinant(M, rows, first + 1, sub);
        if (minor.empty()) continue;
        add_signed(result, primary::multiply(entry, minor), j % 2 == 1);
    }
    return result;
}

void for_each_subset(size_t total, size_t size, const std::function<void(const std::vector<size_t>&)>& visit) {
    if (size > total) return;
    std::vector<size_t> s(size);
    for (size_t i = 0; i < size; ++i) s[i] = i;
    while (true) {
        visit(s);
        size_t i = size;
        while (i > 0 && s[i - 1] == total - size + i - 1) --i;
        if (i == 0) return;
        ++s[i - 1];
        for (size_t k = i; k < size; ++k) s[k] = s[k - 1] + 1;
    }
}

std::vector<std::vector<Polynomial>> jacobian(const Basis& f, size_t n) {
    std::vector<std::vector<Polynomial>> jac(f.size(), std::vector<Polynomial>(n));
    for (size_t j = 0; j < f.size(); ++j)
        for (size_t i = 0; i < n; ++i) jac[j][i] = derivative(f[j], i);
    return jac;
}

Basis minors(const std::vector<std::vector<Polynomial>>& M, size_t p, size_t n, size_t m) {
    Basis out;
    for_each_subset(p, m, [&](const std::vector<size_t>& rows) {
        for_each_subset(n, m, [&](const std::vector<size_t>& cols) {
            Polynomial d = determinant(M, rows, 0, cols);
            if (!d.empty()) out.push_back(std::move(d));
        });
    });
    return out;
}

// The n x n minors Delta_j of the (n+1) x n Jacobian, row j deleted (unsigned).
Basis maximal_minors(const Basis& f, size_t n) {
    const auto jac = jacobian(f, n);
    std::vector<size_t> cols(n);
    std::iota(cols.begin(), cols.end(), 0);
    Basis out;
    for (size_t j = 0; j < f.size(); ++j) {
        std::vector<size_t> rows;
        for (size_t k = 0; k < f.size(); ++k) if (k != j) rows.push_back(k);
        out.push_back(determinant(jac, rows, 0, cols));
    }
    return out;
}

int local_dimension(const Basis& ideal, const std::vector<std::string>& names) {
    Basis nonzero;
    for (const auto& g : ideal) if (!g.empty()) nonzero.push_back(g);
    if (nonzero.empty()) return static_cast<int>(names.size());
    try {
        return dimension_at_point(nonzero, names, std::vector<mpq_class>(names.size()), false, false).dimension;
    } catch (const PointOutsideScheme&) {
        return -1;
    }
}

// A positive grading of every component (as in native/ae_graded.cpp).
std::optional<std::vector<int>> positive_grading(const Basis& map, size_t n) {
    std::vector<Powers> differences;
    bool ordinary = true;
    for (const auto& f : map) {
        if (f.empty()) continue;
        const auto& first = f.begin()->first;
        for (auto it = std::next(f.begin()); it != f.end(); ++it) {
            Powers row(n);
            for (size_t j = 0; j < n; ++j) row[j] = it->first[j] - first[j];
            ordinary &= total_degree(row) == 0;
            differences.push_back(std::move(row));
        }
    }
    if (ordinary) return std::vector<int>(n, 1);
    fmpz_mat_t equations, kernel;
    fmpz_mat_init(equations, differences.size(), n);
    fmpz_mat_init(kernel, n, n);
    for (size_t i = 0; i < differences.size(); ++i)
        for (size_t j = 0; j < n; ++j)
            fmpz_set_mpz(fmpz_mat_entry(equations, i, j), differences[i][j].get_mpz_t());
    const slong nullity = rational::nullspace(kernel, equations);
    Powers weights(n);
    for (slong k = 0; k < nullity; ++k) {
        int orientation = 0;
        for (size_t j = 0; j < n; ++j)
            if ((orientation = fmpz_sgn(fmpz_mat_entry(kernel, j, k))) != 0) break;
        for (size_t j = 0; j < n; ++j) {
            mpz_class value;
            fmpz_get_mpz(value.get_mpz_t(), fmpz_mat_entry(kernel, j, k));
            weights[j] += orientation * value;
        }
    }
    fmpz_mat_clear(kernel);
    fmpz_mat_clear(equations);
    mpz_class common = 0;
    for (const auto& weight : weights) {
        if (weight <= 0) return std::nullopt;
        mpz_gcd(common.get_mpz_t(), common.get_mpz_t(), weight.get_mpz_t());
    }
    std::vector<int> out;
    for (auto& weight : weights) {
        weight /= common;
        if (weight > 10000) return std::nullopt;
        out.push_back(static_cast<int>(weight.get_si()));
    }
    // The null vector only equalizes the terms; check every component.
    for (const auto& f : map) {
        if (f.empty()) continue;
        const long d = weighted_degree(f.begin()->first, out);
        for (const auto& [e, c] : f) if (weighted_degree(e, out) != d) return std::nullopt;
    }
    return out;
}

// The lowest weighted parts f0_j and their degrees d_j.
std::pair<Basis, std::vector<int>> initial_part(const Basis& f, const std::vector<int>& w) {
    Basis f0;
    std::vector<int> d;
    for (const auto& g : f) {
        long low = -1;
        for (const auto& [e, c] : g) {
            const long t = weighted_degree(e, w);
            if (low < 0 || t < low) low = t;
        }
        Polynomial h;
        for (const auto& [e, c] : g) if (weighted_degree(e, w) == low) h.emplace(e, c);
        f0.push_back(std::move(h));
        d.push_back(static_cast<int>(low));
    }
    return {f0, d};
}


// ---------------------------------------------------------------------------
// Weight candidates.

std::vector<std::vector<int>> weight_candidates(const Basis& f, size_t n, unsigned limit) {
    std::vector<std::vector<int>> pool;
    std::set<std::vector<int>> seen;
    auto add = [&](std::vector<long> v) {
        long g = 0;
        for (auto x : v) {
            if (x <= 0 || x > 64) return;
            g = std::gcd(g, x);
        }
        std::vector<int> w;
        for (auto x : v) w.push_back(static_cast<int>(x / g));
        if (seen.insert(w).second) pool.push_back(w);
    };
    add(std::vector<long>(n, 1));
    if (n >= 2) {
        // Differences of exponents inside one component: weights giving ties.
        std::set<std::vector<long>> diffs;
        for (const auto& g : f) {
            std::vector<Exps> terms;
            for (const auto& [e, c] : g) terms.push_back(small_exps(e));
            for (size_t a = 0; a < terms.size() && diffs.size() < 60; ++a)
                for (size_t b = a + 1; b < terms.size() && diffs.size() < 60; ++b) {
                    std::vector<long> v(n);
                    bool pos = false, neg = false;
                    long gg = 0;
                    for (size_t i = 0; i < n; ++i) {
                        v[i] = static_cast<long>(terms[a][i]) - static_cast<long>(terms[b][i]);
                        pos |= v[i] > 0;
                        neg |= v[i] < 0;
                        gg = std::gcd(gg, std::labs(v[i]));
                    }
                    if (!pos || !neg) continue;  // no positive weight makes them tie
                    for (auto& x : v) x /= gg;
                    if (v[0] < 0 || (v[0] == 0 && std::find_if(v.begin(), v.end(), [](long x) { return x; }) != v.end()
                                     && *std::find_if(v.begin(), v.end(), [](long x) { return x; }) < 0))
                        for (auto& x : v) x = -x;
                    diffs.insert(v);
                }
        }
        std::vector<std::vector<long>> D(diffs.begin(), diffs.end());
        if (n == 2) {
            // Every initial part comes from a tie ratio w_1/w_2 (an edge of a
            // Newton polygon) or from an open interval between consecutive
            // ratios (vertices only): one weight vector of each kind
            // enumerates all initial parts.
            std::vector<std::pair<long, long>> ratios;
            for (const auto& v : D) {
                const long a = std::labs(v[1]), b = std::labs(v[0]), g = std::gcd(a, b);
                ratios.push_back({a / g, b / g});
            }
            auto less = [](const std::pair<long, long>& u, const std::pair<long, long>& v) {
                return u.first * v.second < v.first * u.second;
            };
            std::sort(ratios.begin(), ratios.end(), less);
            ratios.erase(std::unique(ratios.begin(), ratios.end()), ratios.end());
            for (const auto& [a, b] : ratios) add({a, b});
            if (!ratios.empty()) {
                add({ratios.front().first, 2 * ratios.front().second});
                for (size_t k = 0; k + 1 < ratios.size(); ++k)
                    add({ratios[k].first + ratios[k + 1].first, ratios[k].second + ratios[k + 1].second});
                add({2 * ratios.back().first, ratios.back().second});
            }
        } else {
            // Positive null vectors of n-1 differences.
            size_t tried = 0;
            for_each_subset(D.size(), n - 1, [&](const std::vector<size_t>& s) {
                if (++tried > 4000) return;
                fmpz_mat_t A, kernel;
                fmpz_mat_init(A, n - 1, n);
                fmpz_mat_init(kernel, n, n);
                for (size_t r = 0; r < n - 1; ++r)
                    for (size_t i = 0; i < n; ++i) fmpz_set_si(fmpz_mat_entry(A, r, i), D[s[r]][i]);
                if (rational::nullspace(kernel, A) == 1) {
                    std::vector<long> v(n);
                    bool fits = true;
                    for (size_t i = 0; i < n; ++i) {
                        if (!fmpz_fits_si(fmpz_mat_entry(kernel, i, 0))) fits = false;
                        else v[i] = fmpz_get_si(fmpz_mat_entry(kernel, i, 0));
                    }
                    if (fits && v[0] < 0) for (auto& x : v) x = -x;
                    if (fits) add(v);
                }
                fmpz_mat_clear(A);
                fmpz_mat_clear(kernel);
            });
        }
        // A few small vectors.
        if (n == 2) {
            for (auto v : std::vector<std::vector<long>>{{1, 2}, {2, 1}}) add(v);
        } else {
            for (size_t i = 0; i < n; ++i) {
                std::vector<long> v(n, 1);
                v[i] = 2;
                add(v);
            }
            for (size_t i = 0; i < n; ++i) {
                std::vector<long> v(n, 2);
                v[i] = 1;
                add(v);
            }
        }
    }
    // Richer initial parts (more ties) first, then small weights; (1,...,1) stays first.
    std::vector<std::pair<std::tuple<int, int, int>, size_t>> keyed;
    for (size_t k = 1; k < pool.size(); ++k) {
        const auto& w = pool[k];
        int ties = 0;
        for (const auto& g : initial_part(f, w).first) ties += static_cast<int>(g.size()) - 1;
        keyed.push_back({{-ties, *std::max_element(w.begin(), w.end()),
                          std::accumulate(w.begin(), w.end(), 0)}, k});
    }
    std::stable_sort(keyed.begin(), keyed.end());
    std::vector<std::vector<int>> out{pool[0]};
    for (const auto& [key, k] : keyed) {
        if (out.size() >= limit) break;
        out.push_back(pool[k]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// The graded pieces of N(f0): exact coranks of the weight blocks.

struct Pieces {
    int first = 0;                 // weight of dims[0]
    std::vector<long> dims;        // dim N(f0)_q, or its modular upper bound
    std::vector<long> columns;     // dim theta_q
    std::vector<long> source;      // sum_i H_R(q + w_i)
    int last = 0;                  // Q0
    size_t C = 0;                  // sum of columns through Q0
    std::string route;             // how N(f0)_q = 0 for q > Q0 is certified
    bool exact = false;            // dims are the exact dimensions
};

// What Atlas's record of f0 certifies about the tail of N(f0).
struct TailInfo {
    std::optional<int> last_weight;   // N(f0)_q = 0 for q > last_weight, in our grading
    std::optional<unsigned> contact;  // m^k M in (f0) M, M = theta/df0 R^n
};

// The pieces N(f0)_q from the weight-q blocks of the generator matrix of f0.
// A modular corank bounds dim N(f0)_q from above; a zero modular corank is
// a zero rational one. Q0 is the last weight with a nonzero (modular)
// corank before a certified zero tail:
//  (a) Atlas's own last_weight in the same grading;
//  (b) Atlas's contact order k: for q > G = (k-1) max w - min d,
//      N_q = sum f0_j N_(q-d_j) over the f0_j of order <= k (Nakayama, see
//      native/map-germ-algorithms.md, Choosing the projection and certifying
//      the tail), so 'needed' consecutive zero pieces ending at or above G
//      give every later piece zero;
//  (c) otherwise exact ranks: once the exact partial sum reaches V0 = codim f0,
//      every later piece vanishes.
std::optional<Pieces> graded_pieces(const Basis& f0, size_t n, const std::vector<int>& w, const std::vector<int>& d,
                                    long V0, const TailInfo& tail, Guard& guard, std::string& why) {
    const size_t p = f0.size();
    const int dmax = *std::max_element(d.begin(), d.end());
    const int dmin = *std::min_element(d.begin(), d.end());
    const int wmax = *std::max_element(w.begin(), w.end());
    const auto jac = jacobian(f0, n);
    const bool by_last = tail.last_weight.has_value();
    const bool by_contact = !by_last && tail.contact.has_value();
    const bool by_sum = !by_last && !by_contact;
    int G = 0, needed = 1;
    if (by_contact) {
        const unsigned k = std::max(1u, *tail.contact);
        G = static_cast<int>(k - 1) * wmax - dmin;
        for (size_t j = 0; j < p; ++j) {
            unsigned order = ~0u;
            for (const auto& [e, c] : f0[j]) order = std::min<unsigned>(order, total_degree(e).get_ui());
            if (order <= k) needed = std::max(needed, d[j]);
        }
    }
    // Integer rows: clear denominators of each polynomial once.
    struct Terms { std::vector<std::pair<Exps, mpz_class>> t; };
    auto integral = [](const Polynomial& g) {
        Terms out;
        mpz_class den = 1;
        for (const auto& [e, c] : g) mpz_lcm(den.get_mpz_t(), den.get_mpz_t(), c.get_den_mpz_t());
        for (const auto& [e, c] : g) out.t.push_back({small_exps(e), mpz_class(c * den)});
        return out;
    };
    std::vector<std::vector<Terms>> dj(n, std::vector<Terms>(p));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < p; ++j) dj[i][j] = integral(jac[j][i]);
    std::optional<WMonomials> M, T;
    std::vector<Terms> powers;  // f0^b (integral) by id of T
    std::vector<Polynomial> exact_powers;
    const ulong prime = n_nextprime(UWORD(1) << 61, 1);
    Pieces out;
    out.first = -dmax;
    out.route = by_last ? "atlas_last_weight" : by_contact ? "contact_order" : "exact_sum";
    out.exact = true;
    long sum = 0;
    int last = -dmax - 1, zeros = 0;
    for (int q = -dmax;; ++q) {
        if (q > 20000) {
            why = "no certified zero tail of N(f0) by weight 20000";
            return std::nullopt;
        }
        guard.check();
        const int need = q + dmax + wmax;
        if (!M || M->top < need) M.emplace(w, std::max(need, 2 * (M ? M->top : 8)), 4000000, guard);
        const int tneed = q + dmax;
        if (!T || T->top < tneed) {
            T.emplace(d, std::max(tneed, 2 * (T ? T->top : 8)), 4000000, guard);
            powers.clear();
            exact_powers.clear();
        }
        // f0^b for every b of T, in id order (parents come first).
        while (exact_powers.size() < T->size()) {
            const Index b = static_cast<Index>(exact_powers.size());
            if (b == 0) {
                Polynomial one;
                one.emplace(Powers(n), mpq_class(1));
                exact_powers.push_back(std::move(one));
            } else {
                guard.use(exact_powers[T->parent[b]].size() * f0[T->axis[b]].size());
                exact_powers.push_back(primary::multiply(exact_powers[T->parent[b]], f0[T->axis[b]]));
            }
            powers.push_back(integral(exact_powers.back()));
        }
        // Columns (a, j) with |a| = q + d_j.
        std::unordered_map<size_t, slong> col;
        slong ncols = 0;
        for (size_t j = 0; j < p; ++j)
            for (Index m = M->begin(q + d[j]); m < M->end(q + d[j]); ++m) col[size_t(m) * p + j] = ncols++;
        long source = 0;
        for (size_t i = 0; i < n; ++i) source += M->end(q + w[i]) - M->begin(q + w[i]);
        std::vector<std::vector<std::pair<slong, const mpz_class*>>> rows;
        auto column_of = [&](const unsigned* a, const Exps& e, size_t j) -> slong {
            Exps s(n);
            for (size_t i = 0; i < n; ++i) s[i] = (a ? a[i] : 0) + e[i];
            const Index m = M->id(s);
            if (m == missing) throw std::logic_error("tm_init: a weighted monomial is missing from the table.");
            return col.at(size_t(m) * p + j);
        };
        if (ncols) {
            for (size_t i = 0; i < n; ++i)
                for (Index m = M->begin(q + w[i]); m < M->end(q + w[i]); ++m) {
                    std::vector<std::pair<slong, const mpz_class*>> r;
                    for (size_t j = 0; j < p; ++j)
                        for (const auto& [e, c] : dj[i][j].t) r.push_back({column_of(M->exp(m), e, j), &c});
                    if (!r.empty()) rows.push_back(std::move(r));
                }
            for (size_t j = 0; j < p; ++j)
                for (Index b = T->begin(q + d[j]); b < T->end(q + d[j]); ++b) {
                    std::vector<std::pair<slong, const mpz_class*>> r;
                    for (const auto& [e, c] : powers[b].t) r.push_back({column_of(nullptr, e, j), &c});
                    if (!r.empty()) rows.push_back(std::move(r));
                }
        }
        long dim = 0;
        if (ncols) {
            const slong nrows = static_cast<slong>(rows.size());
            if (static_cast<double>(nrows) * ncols > 3.0e7) {
                why = "a weight block of f0 is too large (" + std::to_string(nrows) + " x " + std::to_string(ncols) + ")";
                return std::nullopt;
            }
            guard.use(static_cast<size_t>(nrows) * ncols + 1);
            slong rank = 0;
            if (nrows) {
                nmod_mat_t A;
                nmod_mat_init(A, nrows, ncols, prime);
                for (slong r = 0; r < nrows; ++r)
                    for (const auto& [c, v] : rows[r])
                        nmod_mat_entry(A, r, c) = mpz_fdiv_ui(v->get_mpz_t(), prime);
                rank = modular::rank(A);
                nmod_mat_clear(A);
                // rank_QQ >= rank_p, and equality is forced when rank_p is maximal.
                if (rank < std::min(nrows, ncols)) {
                    if (by_sum) {
                        fmpz_mat_t Z;
                        fmpz_mat_init(Z, nrows, ncols);
                        for (slong r = 0; r < nrows; ++r)
                            for (const auto& [c, v] : rows[r]) fmpz_set_mpz(fmpz_mat_entry(Z, r, c), v->get_mpz_t());
                        rank = rational::rank(Z);
                        fmpz_mat_clear(Z);
                    } else {
                        out.exact = false;
                    }
                }
            }
            dim = ncols - rank;
        }
        out.dims.push_back(dim);
        out.columns.push_back(ncols);
        out.source.push_back(source);
        sum += dim;
        if (dim) last = q;
        zeros = dim ? 0 : zeros + 1;
        bool done = false;
        if (by_sum) {
            if (sum > V0) {
                why = "the graded pieces of f0 exceed codim f0 = " + std::to_string(V0);
                return std::nullopt;
            }
            done = sum == V0;
        } else if (by_last) {
            done = q >= *tail.last_weight;
        } else {
            done = q >= G && zeros >= needed;
        }
        if (!done) continue;
        // Sum of the (upper bounds of the) pieces through Q0 is at least V0.
        long through = 0;
        for (int k = out.first; k <= last; ++k) through += out.dims[k - out.first];
        if (through < V0) {
            why = "the modular pieces of f0 sum to " + std::to_string(through) + " < codim f0 = " + std::to_string(V0);
            return std::nullopt;
        }
        if (through == V0) out.exact = true;  // every bound is attained
        out.last = last;
        size_t C = 0;
        for (int k = out.first; k <= last; ++k) C += out.columns[k - out.first];
        out.C = C;
        out.dims.resize(last - out.first + 1 > 0 ? last - out.first + 1 : 0);
        out.columns.resize(out.dims.size());
        out.source.resize(out.dims.size());
        return out;
    }
}

// ---------------------------------------------------------------------------
// Ranks of the truncated generator matrix of f.

struct Images {
    // f_j as rows of monomial ids with their coefficients, by increasing id.
    template <class F>
    static std::vector<Row<F>> of(const Basis& f, const WMonomials& M) {
        std::vector<Row<F>> out(f.size());
        for (size_t j = 0; j < f.size(); ++j) {
            for (const auto& [e, c] : f[j]) {
                const Exps a = small_exps(e);
                if (M.weight_of(a.data()) > M.top) continue;
                const Index m = M.id(a);
                if (m == missing) continue;
                K::Term<F> t{m, F()};
                K::assign(t.value, c);
                if (!K::is_zero(t.value)) out[j].push_back(std::move(t));
            }
            K::sort_columns(out[j]);
        }
        return out;
    }
};

template <class F>
Row<F> multiply(const Row<F>& normal, const Row<F>& image, const WColumns& cols, Guard& guard) {
    if (normal.empty()) return {};
    Row<F> terms;
    const int lead = cols.cw[normal.front().col];
    for (const auto& a : image) {
        const int aw = cols.M.weight[a.col];
        if (lead + aw > cols.Q) break;
        for (const auto& t : normal) {
            if (cols.cw[t.col] + aw > cols.Q) break;
            guard.use(1);
            terms.push_back({cols.shift(t.col, a.col), F()});
            K::set_product(terms.back().value, t.value, a.value);
        }
    }
    return K::collect(std::move(terms));
}

struct RankStats {
    size_t rank = 0, jacobian = 0, span = 0, products = 0;
    double ms_jacobian = 0, ms_span = 0;
    int top = std::numeric_limits<int>::min();  // largest weight of a non-pivot column (vector, mod p)
    std::vector<long> pivots;                   // pivots by monomial weight (scalar, mod p)
};

// rank of the generators of T(f) in theta/F_(>Q): the module standard basis of
// the df part, then the target products modulo it (independent ones extended).
// The echelon forms of a modular rank, kept for the lifted certificate.
struct ModEchelon {
    std::unique_ptr<WEchelon<Residue>> jac;
    std::unique_ptr<Span<Residue>> span;
    bool pivot(Index col) const { return span->e.occupied(col); }
    const Row<Residue>& pivot_row(Index col) { return span->e.pivot_row(col); }
};

template <class F>
RankStats vector_rank(const Basis& f, size_t n, const WColumns& cols, Guard& guard, ModEchelon* keep = nullptr) {
    const size_t p = f.size();
    const WMonomials& M = cols.M;
    RankStats stats;
    auto t0 = Clock::now();
    guard.stage = std::string(std::is_same_v<F, Residue> ? "modular" : "exact") + " vector Jacobian module";
    auto jac_owner = std::make_unique<WEchelon<F>>(cols.size(), guard);
    WEchelon<F>& jac = *jac_owner;
    {
        std::vector<Row<F>> gens(n);
        for (size_t j = 0; j < p; ++j)
            for (const auto& [e, c] : f[j]) {
                Exps a = small_exps(e);
                for (size_t i = 0; i < n; ++i) {
                    if (!a[i]) continue;
                    --a[i];
                    if (M.weight_of(a.data()) - cols.d[j] <= cols.Q) {
                        const Index col = cols.column(M.id(a), static_cast<unsigned>(j));
                        if (col != missing) {
                            K::Term<F> t{col, F()};
                            K::assign(t.value, c * static_cast<long>(a[i] + 1));
                            if (!K::is_zero(t.value)) gens[i].push_back(std::move(t));
                        }
                    }
                    ++a[i];
                }
            }
        for (auto& g : gens) K::sort_columns(g);
        jac.standard_basis(gens, cols);
    }
    stats.jacobian = jac.pivots.size();
    stats.ms_jacobian = ms_since(t0);
    t0 = Clock::now();
    guard.stage = std::string(std::is_same_v<F, Residue> ? "modular" : "exact") + " vector target span";
    const auto images = Images::of<F>(f, M);
    auto span_owner = std::make_unique<Span<F>>(cols.size(), guard, &jac);
    Span<F>& span = *span_owner;
    struct Product { Exps b; unsigned k; Row<F> normal; };
    std::vector<Product> independent;
    std::set<Exps> visited;
    for (unsigned k = 0; k < p; ++k) {
        const Index col = cols.column(0, k);
        if (col == missing) continue;
        Row<F> unit(1);
        unit[0].col = col;
        K::set_one(unit[0].value);
        Row<F> normal = jac.remainder(std::move(unit));
        ++stats.products;
        if (span.insert(normal)) independent.push_back({Exps(p), k, std::move(normal)});
    }
    size_t begin = 0;
    while (begin < independent.size()) {
        const size_t end = independent.size();
        std::vector<Product> candidates;
        for (size_t i = begin; i < end; ++i) {
            for (size_t j = 0; j < p; ++j) {
                if (images[j].empty()) continue;
                Exps key = independent[i].b;
                ++key[j];
                key.push_back(independent[i].k);
                if (!visited.insert(key).second) continue;
                key.pop_back();
                Row<F> product = multiply(independent[i].normal, images[j], cols, guard);
                if (product.empty()) continue;
                Row<F> normal = jac.remainder(std::move(product));
                ++stats.products;
                if (!normal.empty()) candidates.push_back({std::move(key), independent[i].k, std::move(normal)});
            }
            independent[i].normal = Row<F>();
        }
        if constexpr (std::is_same_v<F, Rational>)
            std::stable_sort(candidates.begin(), candidates.end(),
                             [](const Product& a, const Product& b) { return a.normal.size() < b.normal.size(); });
        for (auto& c : candidates)
            if (span.insert(c.normal)) independent.push_back(std::move(c));
        guard.progress = span.rank();
        begin = end;
    }
    stats.span = span.rank();
    stats.rank = stats.jacobian + stats.span;
    if constexpr (std::is_same_v<F, Residue>)
        for (Index col = cols.size(); col > 0; --col)
            if (!span.e.occupied(col - 1)) {
                stats.top = cols.cw[col - 1];
                break;
            }
    stats.ms_span = ms_since(t0);
    if constexpr (std::is_same_v<F, Residue>)
        if (keep) {
            keep->jac = std::move(jac_owner);
            keep->span = std::move(span_owner);
        }
    return stats;
}

// rank of {Delta_j f^b} in R/R_(>Q1): a scalar span closed under the f_k.
template <class F>
RankStats scalar_rank(const Basis& f, const Basis& deltas, const WColumns& cols, Guard& guard) {
    const size_t p = f.size();
    const WMonomials& M = cols.M;
    RankStats stats;
    auto t0 = Clock::now();
    guard.stage = std::string(std::is_same_v<F, Residue> ? "modular" : "exact") + " scalar span";
    const auto images = Images::of<F>(f, M);
    std::optional<WEchelon<Residue>> mod;
    std::optional<ZSpan> exact;
    if constexpr (std::is_same_v<F, Residue>) mod.emplace(cols.size(), guard);
    else exact.emplace(cols.size(), guard);
    auto insert = [&](const Row<F>& r) {
        if constexpr (std::is_same_v<F, Residue>) return mod->insert(r);
        else return exact->insert(r);
    };
    struct Product { Exps b; unsigned k; Row<F> row; };
    std::vector<Product> independent;
    std::set<Exps> visited;
    for (unsigned k = 0; k < p; ++k) {
        Row<F> r;
        for (const auto& [e, c] : deltas[k]) {
            const Exps a = small_exps(e);
            if (M.weight_of(a.data()) > cols.Q) continue;
            K::Term<F> t{cols.column(M.id(a), 0), F()};
            K::assign(t.value, c);
            if (t.col != missing && !K::is_zero(t.value)) r.push_back(std::move(t));
        }
        K::sort_columns(r);
        ++stats.products;
        if (!r.empty() && insert(r)) independent.push_back({Exps(p), k, std::move(r)});
    }
    size_t begin = 0;
    while (begin < independent.size()) {
        const size_t end = independent.size();
        std::vector<Product> candidates;
        for (size_t i = begin; i < end; ++i) {
            for (size_t j = 0; j < p; ++j) {
                if (images[j].empty()) continue;
                Exps key = independent[i].b;
                ++key[j];
                key.push_back(independent[i].k);
                if (!visited.insert(key).second) continue;
                key.pop_back();
                Row<F> product = multiply(independent[i].row, images[j], cols, guard);
                ++stats.products;
                if (!product.empty()) candidates.push_back({std::move(key), independent[i].k, std::move(product)});
            }
            independent[i].row = Row<F>();
        }
        if constexpr (std::is_same_v<F, Rational>)
            std::stable_sort(candidates.begin(), candidates.end(),
                             [](const Product& a, const Product& b) { return a.row.size() < b.row.size(); });
        for (auto& c : candidates)
            if (insert(c.row)) independent.push_back(std::move(c));
        guard.progress = mod ? mod->pivots.size() : exact->rank();
        begin = end;
    }
    stats.span = mod ? mod->pivots.size() : exact->rank();
    stats.rank = stats.span;
    if (mod) {
        stats.pivots.assign(std::max(cols.Q, 0) + 1, 0);
        for (Index pivot : mod->pivots) ++stats.pivots[M.weight[cols.mono[pivot]]];
    }
    stats.ms_span = ms_since(t0);
    return stats;
}

// Grade two of the signed maximal minors of df0: all vanish at 0 and their gcd is constant.
bool grade_two(const Basis& minors0, size_t n) {
    fmpz_mpoly_ctx_t ctx;
    fmpz_mpoly_ctx_init(ctx, n, ORD_LEX);
    fmpz_mpoly_t g, h;
    fmpz_mpoly_init(g, ctx);
    fmpz_mpoly_init(h, ctx);
    bool valid = true;
    std::vector<ulong> e(n);
    for (const auto& m : minors0) {
        if (!valid) break;
        if (m.empty()) continue;
        mpz_class den = 1;
        for (const auto& [x, c] : m) mpz_lcm(den.get_mpz_t(), den.get_mpz_t(), c.get_den_mpz_t());
        fmpz_mpoly_zero(h, ctx);
        for (const auto& [x, c] : m) {
            bool constant = true;
            for (size_t i = 0; i < n; ++i) {
                e[i] = x[i].get_ui();
                constant = constant && e[i] == 0;
            }
            if (constant) valid = false;
            const mpz_class v = mpz_class(c * den);
            fmpz_t z;
            fmpz_init(z);
            fmpz_set_mpz(z, v.get_mpz_t());
            fmpz_mpoly_set_coeff_fmpz_ui(h, z, e.data(), ctx);
            fmpz_clear(z);
        }
        valid = valid && fmpz_mpoly_gcd(g, g, h, ctx);
    }
    valid = valid && !fmpz_mpoly_is_zero(g, ctx) && fmpz_mpoly_is_fmpz(g, ctx);
    fmpz_mpoly_clear(g, ctx);
    fmpz_mpoly_clear(h, ctx);
    fmpz_mpoly_ctx_clear(ctx);
    return valid;
}

std::optional<ulong> screening_prime(const Basis& f) {
    ulong prime = UWORD(1) << 61;
    for (int tries = 0; tries < 16; ++tries) {
        prime = n_nextprime(prime, 1);
        bool divides = false;
        for (const auto& component : f)
            for (const auto& [powers, c] : component)
                divides = divides || mpz_divisible_ui_p(c.get_num_mpz_t(), prime)
                                  || mpz_divisible_ui_p(c.get_den_mpz_t(), prime);
        if (!divides) return prime;
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// The lifted dual certificate (header comment, step 6).

ulong next_good_prime(const Basis& f, ulong after) {
    ulong prime = after;
    for (;;) {
        prime = n_nextprime(prime, 1);
        bool divides = false;
        for (const auto& component : f)
            for (const auto& [powers, c] : component)
                divides = divides || mpz_divisible_ui_p(c.get_num_mpz_t(), prime)
                                  || mpz_divisible_ui_p(c.get_den_mpz_t(), prime);
        if (!divides) return prime;
    }
}

std::vector<Index> nonpivots(const ModEchelon& E, Index C) {
    std::vector<Index> N;
    for (Index col = 0; col < C; ++col)
        if (!E.pivot(col)) N.push_back(col);
    return N;
}

// The reduced dual rows modulo the prime of this thread: u_k is 1 at the
// non-pivot S[k], 0 at the other non-pivots and kills every echelon row
// (back substitution from the highest pivot down). Column-major: u[col*s+k].
std::vector<ulong> dual_rows(ModEchelon& E, Index C, const std::vector<Index>& S, Guard& guard) {
    const size_t s = S.size();
    const nmod_t mod = K::screen_modulus;
    std::vector<ulong> u(size_t(C) * s, 0);
    std::vector<long> which(C, -1);
    for (size_t k = 0; k < s; ++k) which[S[k]] = static_cast<long>(k);
    std::vector<ulong> acc(s);
    for (Index col = C; col-- > 0;) {
        if (!E.pivot(col)) {
            if (which[col] >= 0) u[size_t(col) * s + which[col]] = 1;
            continue;
        }
        const Row<Residue>& r = E.pivot_row(col);
        if (r.size() < 2) continue;
        guard.use(r.size() * s);
        std::fill(acc.begin(), acc.end(), 0);
        for (size_t i = 1; i < r.size(); ++i) {
            const ulong a = r[i].value.v;
            const ulong* src = &u[size_t(r[i].col) * s];
            for (size_t k = 0; k < s; ++k)
                if (src[k]) acc[k] = nmod_add(acc[k], nmod_mul(a, src[k], mod), mod);
        }
        ulong* dst = &u[size_t(col) * s];
        for (size_t k = 0; k < s; ++k) dst[k] = nmod_neg(acc[k], mod);
    }
    return u;
}

// The action of f_l on V/T' in the basis of the non-pivots, stored for the
// transposed action on functionals: act[l][b] lists (a, coeff) with coeff the
// coefficient of e_N[b] in the normal form of f_l e_N[a].
using Action = std::vector<std::vector<std::pair<Index, ulong>>>;
std::vector<Action> quotient_action(const Basis& f, ModEchelon& E, const WColumns& cols, const std::vector<Index>& N,
                                    Guard& guard) {
    std::vector<Index> pos(cols.size(), missing);
    for (Index a = 0; a < N.size(); ++a) pos[N[a]] = a;
    const auto images = Images::of<Residue>(f, cols.M);
    std::vector<Action> act(f.size(), Action(N.size()));
    for (size_t l = 0; l < f.size(); ++l)
        for (Index a = 0; a < N.size(); ++a) {
            Row<Residue> unit(1);
            unit[0].col = N[a];
            unit[0].value.v = 1;
            Row<Residue> nf = E.span->e.normal_form(multiply(unit, images[l], cols, guard));
            for (const auto& t : nf) {
                if (pos[t.col] == missing) throw std::logic_error("tm_init: normal form outside the non-pivots.");
                act[l][pos[t.col]].push_back({a, t.value.v});
            }
        }
    return act;
}

// Adds to W (functionals restricted to the non-pivots, an isomorphic image of
// (V/T')^*) the closure of v under phi -> phi o M_(f_l). W stays closed:
// the image of every stored row is reduced and stored in turn.
void orbit_add(WEchelon<Residue>& W, Row<Residue> v, const std::vector<Action>& act, size_t c, Guard& guard) {
    if (v.empty() || !W.insert(std::move(v))) return;
    std::vector<Row<Residue>> queue{W.row(W.pivots.back())};
    while (!queue.empty() && W.pivots.size() < c) {
        Row<Residue> r = std::move(queue.back());
        queue.pop_back();
        for (const auto& A : act) {
            Row<Residue> terms;
            for (const auto& t : r)
                for (const auto& [a, coeff] : A[t.col]) {
                    guard.use(1);
                    terms.push_back({a, Residue{nmod_mul(coeff, t.value.v, K::screen_modulus)}});
                }
            Row<Residue> image = K::collect(std::move(terms));
            if (!image.empty() && W.insert(std::move(image))) queue.push_back(W.row(W.pivots.back()));
        }
    }
}

// Greedy generators of (V/T')^* under the target ring: dual basis vectors
// from the highest non-pivot down, kept when outside the orbit span so far.
std::vector<Index> orbit_generators(const std::vector<Action>& act, size_t c, Guard& guard) {
    WEchelon<Residue> W(c, guard);
    std::vector<Index> kept;
    for (Index a = static_cast<Index>(c); a-- > 0 && W.pivots.size() < c;) {
        Row<Residue> unit(1);
        unit[0].col = a;
        unit[0].value.v = 1;
        if (W.remainder(unit).empty()) continue;
        kept.push_back(a);
        orbit_add(W, std::move(unit), act, c, guard);
    }
    if (W.pivots.size() != c) throw std::logic_error("tm_init: the dual generators do not span.");
    return kept;
}

struct PrimeRun {
    ulong prime = 0;
    std::string failure;  // empty when the prime is usable
    std::vector<ulong> u;
    double ms = 0;
};

// One more prime: the prefix echelon, the same pivots, the dual rows S.
PrimeRun lift_prime(ulong prime, const Basis& f, size_t n, const WColumns& cols, const std::vector<Index>& N,
                    const std::vector<Index>& S, const Guard& proto) {
    PrimeRun run;
    run.prime = prime;
    const auto t0 = Clock::now();
    try {
        nmod_init(&K::screen_modulus, prime);
        Guard guard = proto;
        ModEchelon E;
        vector_rank<Residue>(f, n, cols, guard, &E);
        if (nonpivots(E, cols.size()) != N) run.failure = "pivots differ";
        else run.u = dual_rows(E, cols.size(), S, guard);
        E.span.reset();
        E.jac.reset();
    } catch (const K::UnluckyPrime&) {
        run.failure = "unlucky";
    } catch (const InitLimit& limit) {
        run.failure = "limit:" + limit.what;
    } catch (const std::bad_alloc&) {
        run.failure = "limit:an allocation failure";
    } catch (const std::exception& error) {
        run.failure = std::string("error:") + error.what();
    }
    run.ms = ms_since(t0);
    return run;
}

void crt_add(std::vector<tm::Z>& R, tm::Z& m, const std::vector<ulong>& u, ulong prime) {
    if (fmpz_is_zero(m.v)) {
        R.resize(u.size());
        for (size_t i = 0; i < u.size(); ++i) fmpz_set_ui(R[i].v, u[i]);
        fmpz_set_ui(m.v, prime);
        return;
    }
    for (size_t i = 0; i < u.size(); ++i) fmpz_CRT_ui(R[i].v, R[i].v, m.v, u[i], prime, 0);
    fmpz_mul_ui(m.v, m.v, prime);
}

// Rational reconstruction of every row with a running common denominator,
// then each row scaled to a primitive integer vector. False at a failure.
bool reconstruct(const std::vector<tm::Z>& R, const tm::Z& m, size_t C, size_t s, std::vector<tm::Z>& U,
                 Guard& guard) {
    U.assign(C * s, tm::Z());
    std::vector<tm::Z> dens(C);
    tm::Z D, a, g;
    fmpq_t q;
    fmpq_init(q);
    bool ok = true;
    for (size_t k = 0; k < s && ok; ++k) {
        fmpz_one(D.v);
        for (size_t col = 0; col < C; ++col) {
            const fmpz* r = R[col * s + k].v;
            if (fmpz_is_zero(r)) {
                fmpz_zero(dens[col].v);
                continue;
            }
            guard.use(1);
            fmpz_mul(a.v, r, D.v);
            fmpz_mod(a.v, a.v, m.v);
            if (!fmpq_reconstruct_fmpz(q, a.v, m.v)) {
                ok = false;
                break;
            }
            fmpz_set(U[col * s + k].v, fmpq_numref(q));
            fmpz_mul(D.v, D.v, fmpq_denref(q));
            fmpz_set(dens[col].v, D.v);
        }
        if (!ok) break;
        fmpz_zero(g.v);
        for (size_t col = 0; col < C; ++col) {
            fmpz* x = U[col * s + k].v;
            if (fmpz_is_zero(x)) continue;
            fmpz_divexact(a.v, D.v, dens[col].v);
            fmpz_mul(x, x, a.v);
            fmpz_gcd(g.v, g.v, x);
        }
        if (!fmpz_is_zero(g.v) && !fmpz_is_one(g.v))
            for (size_t col = 0; col < C; ++col) fmpz_divexact(U[col * s + k].v, U[col * s + k].v, g.v);
    }
    fmpq_clear(q);
    return ok;
}

// The integer rows agree, up to the scale U[S[k]], with the residues of a prime outside the CRT.
bool matches(const std::vector<tm::Z>& U, const PrimeRun& run, const std::vector<Index>& S, size_t C) {
    const size_t s = S.size();
    nmod_t mod;
    nmod_init(&mod, run.prime);
    for (size_t k = 0; k < s; ++k) {
        const ulong scale = fmpz_fdiv_ui(U[size_t(S[k]) * s + k].v, run.prime);
        if (!scale) return false;
        for (size_t col = 0; col < C; ++col)
            if (fmpz_fdiv_ui(U[col * s + k].v, run.prime) != nmod_mul(scale, run.u[col * s + k], mod)) return false;
    }
    return true;
}

// Exact checks (a) and (b): every row vanishes on the generators of T' in V.
struct Verification {
    bool ok = true;
    std::string failure;
    size_t gens_a = 0, nnz_a = 0, gens_b = 0, nnz_b = 0;
    double ms_a = 0, ms_b = 0;
};

Verification verify_exact(const Basis& f, size_t n, const WColumns& cols, const std::vector<tm::Z>& U, size_t s,
                          Guard& guard) {
    Verification out;
    const WMonomials& M = cols.M;
    const int t = cols.Q;
    const size_t p = f.size();
    const int dmax = *std::max_element(cols.d.begin(), cols.d.end());
    mpz_class L = 1;
    for (const auto& component : f)
        for (const auto& [e, c] : component) mpz_lcm(L.get_mpz_t(), L.get_mpz_t(), c.get_den_mpz_t());
    auto integer = [&](const mpq_class& c, long factor) {
        tm::Z z;
        const mpz_class v = mpz_class(c * L) * factor;
        fmpz_set_mpz(z.v, v.get_mpz_t());
        return z;
    };
    std::vector<tm::Z> acc(s);
    std::vector<std::pair<Index, const fmpz*>> g;
    auto vanishes = [&]() {
        for (auto& x : acc) fmpz_zero(x.v);
        guard.use(g.size() * s + 1);
        for (const auto& [col, c] : g) {
            const tm::Z* row = &U[size_t(col) * s];
            for (size_t i = 0; i < s; ++i) fmpz_addmul(acc[i].v, c, row[i].v);
        }
        for (const auto& x : acc)
            if (!fmpz_is_zero(x.v)) return false;
        return true;
    };

    // (a) x^a d_k f, |a|_w - w_k <= t.
    auto t0 = Clock::now();
    guard.stage = "lifted: exact check of the Jacobian generators";
    for (size_t k = 0; k < n && out.ok; ++k) {
        struct T { Index m; unsigned j; int w; tm::Z c; };
        std::vector<T> dk;
        for (unsigned j = 0; j < p; ++j)
            for (const auto& [e, c] : f[j]) {
                Exps a = small_exps(e);
                if (!a[k]) continue;
                const long factor = a[k];
                --a[k];
                const int w = M.weight_of(a.data());
                if (w - cols.d[j] > t) continue;
                const Index m = M.id(a);
                if (m == missing) throw std::logic_error("tm_init: a derivative monomial is missing.");
                dk.push_back({m, j, w, integer(c, factor)});
            }
        for (Index a = 0; a < M.size() && out.ok; ++a) {
            g.clear();
            for (const auto& term : dk) {
                if (M.weight[a] + term.w - cols.d[term.j] > t) continue;
                const Index col = cols.column(M.product(a, term.m), term.j);
                if (col == missing) throw std::logic_error("tm_init: a generator column is missing.");
                g.push_back({col, term.c.v});
            }
            if (g.empty()) continue;
            ++out.gens_a;
            out.nnz_a += g.size();
            if (!vanishes()) {
                out.ok = false;
                out.failure = "a row does not vanish on x^a d" + std::to_string(k + 1) + " f";
            }
        }
    }
    out.ms_a = ms_since(t0);
    if (!out.ok) return out;

    // (b) f^b e_j, |b|_d - d_j <= t, by a depth-first walk over b.
    t0 = Clock::now();
    guard.stage = "lifted: exact check of the target products";
    using ZPoly = std::vector<std::pair<Index, tm::Z>>;
    std::vector<ZPoly> Lf(p);
    for (size_t l = 0; l < p; ++l)
        for (const auto& [e, c] : f[l]) {
            const Exps a = small_exps(e);
            if (M.weight_of(a.data()) > t + dmax) continue;
            Lf[l].push_back({M.id(a), integer(c, 1)});
        }
    std::vector<tm::Z> dense(M.size());
    std::vector<char> touched(M.size(), 0);
    std::function<void(const ZPoly&, int, size_t)> visit = [&](const ZPoly& P, int bw, size_t last) {
        for (unsigned j = 0; j < p && out.ok; ++j) {
            if (bw - cols.d[j] > t) continue;
            g.clear();
            for (const auto& [m, c] : P)
                if (M.weight[m] - cols.d[j] <= t) g.push_back({cols.column(m, j), c.v});
            if (g.empty()) continue;
            ++out.gens_b;
            out.nnz_b += g.size();
            if (!vanishes()) {
                out.ok = false;
                out.failure = "a row does not vanish on a target product f^b e_" + std::to_string(j + 1);
            }
        }
        for (size_t l = last; l < p && out.ok; ++l) {
            if (bw + cols.d[l] - dmax > t) continue;
            std::vector<Index> ids;
            for (const auto& [m1, c1] : P)
                for (const auto& [m2, c2] : Lf[l]) {
                    if (M.weight[m1] + M.weight[m2] > t + dmax) continue;
                    guard.use(1);
                    const Index m = M.product(m1, m2);
                    if (!touched[m]) {
                        touched[m] = 1;
                        ids.push_back(m);
                    }
                    fmpz_addmul(dense[m].v, c1.v, c2.v);
                }
            std::sort(ids.begin(), ids.end());
            ZPoly Q;
            for (Index m : ids) {
                touched[m] = 0;
                if (!fmpz_is_zero(dense[m].v)) {
                    Q.push_back({m, tm::Z()});
                    fmpz_swap(Q.back().second.v, dense[m].v);
                }
                fmpz_zero(dense[m].v);
            }
            visit(Q, bw + cols.d[l], l);
        }
    };
    ZPoly one;
    one.push_back({0, tm::Z()});
    fmpz_one(one.back().second.v);
    visit(one, 0, 0);
    out.ms_b = ms_since(t0);
    return out;
}

// dim V/T' >= c over QQ, V = theta/F_(>t), by lifted dual rows; on success
// the codimension is c. Measurements go to info.
bool lifted_certificate(const Basis& f, size_t n, const WMonomials& M, const std::vector<int>& d, int t, long c,
                        ulong first_prime, const TmInitOptions& options, Guard& guard, Json::Value& info,
                        Json::Value& phases, std::string& reason) {
    auto t0 = Clock::now();
    const WColumns cols(M, d, t, options.max_columns);
    const Index C = cols.size();
    info["prefix_weight"] = t;
    info["prefix_columns"] = Json::UInt64(C);
    info["c"] = Json::Int64(c);
    nmod_init(&K::screen_modulus, first_prime);
    guard.stage = "lifted: modular prefix echelon";
    ModEchelon E;
    vector_rank<Residue>(f, n, cols, guard, &E);
    const auto N = nonpivots(E, C);
    phases["lifted_echelon_ms"] = ms_since(t0);
    if (static_cast<long>(N.size()) != c) {
        reason = "The modular codimension at the prefix weight differs from the one at Q0.";
        return false;
    }

    t0 = Clock::now();
    guard.stage = "lifted: action on the quotient";
    const auto act = quotient_action(f, E, cols, N, guard);
    phases["lifted_action_ms"] = ms_since(t0);
    guard.stage = "lifted: dual generators";
    const auto kept = orbit_generators(act, N.size(), guard);  // their closure is all of F_p^c
    phases["lifted_orbit_ms"] = ms_since(t0);
    info["orbit_generators"] = Json::UInt64(kept.size());
    const char* all_env = std::getenv("ATLAS_TM_INIT_LIFT_ALL");
    const bool all = (all_env && std::string(all_env) == "1") || 2 * kept.size() > N.size();
    std::vector<Index> S;
    if (all) S = N;
    else
        for (Index a : kept) S.push_back(N[a]);
    const size_t s = S.size();
    info["dual_generators"] = Json::UInt64(s);
    info["lift_all"] = all;

    t0 = Clock::now();
    guard.stage = "lifted: lifting";
    std::vector<tm::Z> R, U;
    tm::Z m;
    crt_add(R, m, dual_rows(E, C, S, guard), first_prime);
    E.span.reset();
    E.jac.reset();
    Json::Value& per_prime = info["prime_ms"] = Json::Value(Json::arrayValue);
    per_prime.append(Json::Value(static_cast<Json::Int64>(ms_since(t0))));
    size_t used = 1, discarded = 0;
    unsigned threads = std::max(1u, std::min(4u, std::thread::hardware_concurrency()));
    if (const char* e = std::getenv("ATLAS_TM_INIT_THREADS")) threads = std::max(1, std::min(4, std::atoi(e)));
    info["threads"] = threads;
    ulong last = first_prime;
    for (;;) {
        guard.check();
        std::vector<PrimeRun> runs(threads);
        std::vector<ulong> batch;
        for (unsigned i = 0; i < threads; ++i) batch.push_back(last = next_good_prime(f, last));
        if (threads == 1) {
            runs[0] = lift_prime(batch[0], f, n, cols, N, S, guard);
        } else {
            std::vector<std::thread> pool;
            for (unsigned i = 0; i < threads; ++i)
                pool.emplace_back([&, i] { runs[i] = lift_prime(batch[i], f, n, cols, N, S, guard); });
            for (auto& th : pool) th.join();
        }
        std::vector<const PrimeRun*> good;
        for (const auto& r : runs) {
            per_prime.append(Json::Value(static_cast<Json::Int64>(r.ms)));
            if (r.failure.rfind("limit:", 0) == 0) throw InitLimit{r.failure.substr(6)};
            if (r.failure.rfind("error:", 0) == 0) throw std::runtime_error(r.failure.substr(6));
            if (r.failure.empty()) good.push_back(&r);
            else ++discarded;
        }
        info["discarded_primes"] = Json::UInt64(discarded);
        if (discarded > 16) {
            reason = "Too many primes with other pivots.";
            return false;
        }
        if (good.empty()) continue;
        for (size_t i = 0; i + 1 < good.size(); ++i) {
            crt_add(R, m, good[i]->u, good[i]->prime);
            ++used;
        }
        guard.progress = used;
        guard.stage = "lifted: reconstruction";
        const PrimeRun& check = *good.back();
        if (reconstruct(R, m, C, s, U, guard) && matches(U, check, S, C)) break;
        crt_add(R, m, check.u, check.prime);
        ++used;
        guard.stage = "lifted: lifting";
    }
    info["primes_used"] = Json::UInt64(used + 1);
    info["modulus_bits"] = Json::UInt64(fmpz_bits(m.v));
    phases["lifted_lift_ms"] = ms_since(t0);
    R.clear();

    // Sizes of the integer rows by the weight of their non-pivot.
    Json::Value bits(Json::objectValue);
    size_t max_bits = 0;
    for (size_t k = 0; k < s; ++k) {
        size_t b = 0;
        for (size_t col = 0; col < C; ++col) b = std::max<size_t>(b, fmpz_bits(U[col * s + k].v));
        const std::string key = std::to_string(cols.cw[S[k]]);
        bits[key] = Json::UInt64(std::max<Json::UInt64>(bits.get(key, 0).asUInt64(), b));
        max_bits = std::max(max_bits, b);
    }
    info["row_bits_by_weight"] = bits;
    info["row_bits_max"] = Json::UInt64(max_bits);

    // Test hook: a corrupted functional must fail the exact checks.
    if (const char* e = std::getenv("ATLAS_TM_INIT_CORRUPT"); e && std::string(e) == "1") {
        fmpz_add_ui(U[0].v, U[0].v, 1);
        info["corrupted"] = true;
    }

    t0 = Clock::now();
    const auto check = verify_exact(f, n, cols, U, s, guard);
    phases["lifted_verify_ms"] = ms_since(t0);
    info["check_a_generators"] = Json::UInt64(check.gens_a);
    info["check_a_nonzeros"] = Json::UInt64(check.nnz_a);
    info["check_a_ms"] = check.ms_a;
    info["check_b_generators"] = Json::UInt64(check.gens_b);
    info["check_b_nonzeros"] = Json::UInt64(check.nnz_b);
    info["check_b_ms"] = check.ms_b;
    if (!check.ok) {
        reason = "The exact check of the lifted functionals failed (" + check.failure + ").";
        return false;
    }

    // Orbit rank modulo the first prime of the integer rows: a lower bound
    // for rank_QQ {u_i o M_(f^b)} <= dim V/T'. The restriction to the
    // non-pivots identifies (V/T')^* (mod p) with F_p^c. When each row
    // restricts to a nonzero multiple of its own unit vector, the closure is
    // the one of the greedy step, of dimension c; otherwise it is recomputed.
    t0 = Clock::now();
    guard.stage = "lifted: orbit rank";
    nmod_init(&K::screen_modulus, first_prime);
    std::vector<Row<Residue>> restricted(s);
    bool units = true;
    for (size_t k = 0; k < s; ++k) {
        for (Index a = 0; a < N.size(); ++a)
            if (const ulong x = fmpz_fdiv_ui(U[size_t(N[a]) * s + k].v, first_prime))
                restricted[k].push_back({a, Residue{x}});
        units = units && restricted[k].size() == 1 && N[restricted[k][0].col] == S[k];
    }
    size_t rank = N.size();
    info["orbit_rank_route"] = units ? "greedy closure" : "recomputed";
    if (!units) {
        WEchelon<Residue> W(N.size(), guard);
        for (size_t k = 0; k < s && W.pivots.size() < N.size(); ++k)
            orbit_add(W, std::move(restricted[k]), act, N.size(), guard);
        rank = W.pivots.size();
    }
    phases["lifted_orbit_rank_ms"] = ms_since(t0);
    info["orbit_rank"] = Json::UInt64(rank);
    if (static_cast<long>(rank) < c) {
        reason = "The orbit rank of the lifted functionals is " + std::to_string(rank) + " < "
                 + std::to_string(c) + ".";
        return false;
    }
    return true;
}

Json::Value int_array(const std::vector<int>& v) {
    Json::Value a(Json::arrayValue);
    for (int x : v) a.append(x);
    return a;
}

// The tail certificate in Atlas's record of f0, in the grading w. Atlas's
// graded routes use the ordinary grading (graded_tangent_ranks: surfaces
// (x^a, y^b, h_c) up to linear coordinates) or the grading of
// positive_grading (weighted_tangent_ranks); their last_weight is used only
// when that grading is w. The contact order does not depend on a grading.
TailInfo tail_of(const Json::Value& atlas, const Basis& f0, size_t n, const std::vector<int>& w) {
    TailInfo tail;
    const std::string method = atlas.get("method", "").asString();
    if (atlas.isMember("last_weight") && atlas["last_weight"].isInt()) {
        const int L = atlas["last_weight"].asInt();
        if (method == "graded_tangent_ranks" && std::all_of(w.begin(), w.end(), [](int x) { return x == 1; }))
            tail.last_weight = L;
        if (method == "weighted_tangent_ranks")
            if (auto g = positive_grading(f0, n); g && *g == w) tail.last_weight = L;
    }
    if (!tail.last_weight && atlas.isMember("contact_order") && atlas["contact_order"].isIntegral())
        tail.contact = atlas["contact_order"].asUInt();
    return tail;
}

struct Candidate {
    std::vector<int> w, d;
    Basis f0;
    long V0 = 0;
    Pieces pieces;
};

}  // namespace

Json::Value ae_codimension_tm_init(const Basis& f, const std::vector<std::string>& names,
                                   const TmInitOptions& given) {
    if (f.empty() || names.empty())
        throw std::invalid_argument("Provide at least one source coordinate and one map component.");
    const Powers origin(names.size());
    for (const auto& component : f)
        if (component.count(origin)) throw std::invalid_argument("Each map component must vanish at the origin.");
    for (const auto& component : f)
        for (const auto& [e, c] : component) small_exps(e);

    TmInitOptions options = given;
    if (const char* s = std::getenv("ATLAS_TM_INIT_SECONDS")) {
        try { options.max_seconds = std::stod(s); } catch (...) {}
    }
    std::string form_request = "auto";
    if (const char* s = std::getenv("ATLAS_TM_INIT_FORM")) form_request = s;
    if (form_request != "vector" && form_request != "scalar" && form_request != "both") form_request = "auto";
    std::string cert_request = "auto";
    if (const char* s = std::getenv("ATLAS_TM_INIT_CERT")) cert_request = s;
    if (cert_request != "prefix" && cert_request != "lifted") cert_request = "auto";

    const auto started = Clock::now();
    Guard guard;
    guard.deadline = started + std::chrono::milliseconds(static_cast<long>(options.max_seconds * 1000));
    guard.max_resident = options.max_resident_bytes;
    const size_t n = names.size(), p = f.size();

    Json::Value result(Json::objectValue);
    result["method"] = "tm_init";
    result["finite"] = Json::Value();
    result["value"] = Json::Value();
    result["upper_bound"] = Json::Value();
    Json::Value phases(Json::objectValue);
    Json::Value tried(Json::arrayValue);
    auto finish = [&](const std::string& status, const std::string& reason) {
        result["status"] = status;
        if (!reason.empty()) result["reason"] = reason;
        result["phases_ms"] = phases;
        result["candidates"] = tried;
        result["elapsed_ms"] = ms_since(started);
        return result;
    };

    for (const auto& component : f)
        if (component.empty()) return finish("not_applicable", "A component of the map is zero.");

    // Quasi-homogeneous f: Atlas's own graded answer.
    auto t0 = Clock::now();
    if (auto w = positive_grading(f, n)) {
        const Json::Value atlas = ae_codimension(f, names);
        phases["atlas_ms"] = ms_since(t0);
        result["weights"] = int_array(*w);
        result["finite"] = atlas["finite"];
        result["value"] = atlas["value"];
        result["initial_codimension"] = atlas["value"];
        if (atlas["finite"].isBool() && atlas["finite"].asBool()) result["upper_bound"] = atlas["value"];
        result["atlas_method"] = atlas["method"];
        return finish("quasi_homogeneous", atlas["finite"].isNull() ? atlas.get("reason", "").asString() : "");
    }

    // Weight search: usable when Atlas proves f0 finite.
    std::vector<Candidate> usable;
    const auto candidates = weight_candidates(f, n, options.max_candidates);
    for (const auto& w : candidates) {
        if (usable.size() >= 3) break;
        if (!usable.empty() && ms_since(started) > 250.0 * options.max_seconds) break;
        Json::Value entry(Json::objectValue);
        entry["weights"] = int_array(w);
        const auto c0 = Clock::now();
        try {
            auto [f0, d] = initial_part(f, w);
            entry["degrees"] = int_array(d);
            // Cheap necessary conditions: finite singularity type and a critical
            // set no larger than for a germ stable off the origin.
            const auto jac0 = jacobian(f0, n);
            Basis fc = f0;
            if (p <= n) for (auto& m : minors(jac0, p, n, p)) fc.push_back(std::move(m));
            if (local_dimension(fc, names) > 0) {
                entry["outcome"] = "f0 is not of finite singularity type";
            } else if (long e = std::max<long>(0, static_cast<long>(n) - std::labs(static_cast<long>(n) - static_cast<long>(p)) - 1);
                       e < static_cast<long>(n) && local_dimension(minors(jac0, p, n, std::min(n, p)), names) > e) {
                entry["outcome"] = "the critical set of f0 is too large";
            } else {
                const Json::Value atlas = ae_codimension(f0, names);
                entry["atlas_method"] = atlas["method"];
                if (!atlas["finite"].isBool()) {
                    entry["outcome"] = "Atlas does not decide f0";
                } else if (!atlas["finite"].asBool()) {
                    entry["outcome"] = "f0 is not A-finite";
                } else {
                    Candidate c{w, d, f0, std::stol(atlas["value"].asString()), {}};
                    entry["initial_codimension"] = Json::Int64(c.V0);
                    std::string why;
                    if (c.V0 == 0) {
                        entry["outcome"] = "usable";
                        entry["columns"] = 0;
                        usable.push_back(std::move(c));
                    } else if (auto pieces = graded_pieces(f0, n, w, d, c.V0, tail_of(atlas, f0, n, w), guard, why)) {
                        c.pieces = std::move(*pieces);
                        entry["outcome"] = "usable";
                        entry["last_weight"] = c.pieces.last;
                        entry["tail"] = c.pieces.route;
                        entry["columns"] = Json::UInt64(c.pieces.C);
                        usable.push_back(std::move(c));
                    } else {
                        entry["outcome"] = why;
                    }
                }
            }
        } catch (const InitLimit& limit) {
            entry["outcome"] = "stopped by " + limit.what;
        } catch (const std::exception& error) {
            entry["outcome"] = std::string("error: ") + error.what();
        }
        entry["ms"] = ms_since(c0);
        tried.append(entry);
        if (Clock::now() > guard.deadline) break;
    }
    phases["search_ms"] = ms_since(t0);
    if (usable.empty())
        return finish("not_applicable", "No weight vector tried gives an initial part that Atlas proves A-finite.");
    const Candidate* best = &usable[0];
    for (const auto& c : usable)
        if (c.V0 == 0 || (best->V0 != 0 && c.pieces.C < best->pieces.C)) best = &c;
    const Candidate& c = *best;
    result["weights"] = int_array(c.w);
    result["degrees"] = int_array(c.d);
    result["initial_codimension"] = Json::Int64(c.V0);
    result["finite"] = true;
    if (c.V0 == 0) {
        result["value"] = "0";
        result["upper_bound"] = Json::Int64(0);
        result["form"] = "none";
        return finish("exact", "");
    }
    const int Q0 = c.pieces.last;
    result["last_weight"] = Q0;
    result["columns"] = Json::UInt64(c.pieces.C);
    result["upper_bound"] = Json::Int64(c.V0);

    result["tail"] = c.pieces.route;
    result["initial_pieces_exact"] = c.pieces.exact;

    // The form: scalar when p = n+1 and the minors of df0 have grade two.
    bool scalar_ok = false;
    Basis deltas;
    int shift = 0;
    // Both forms agree on every germ tried and the vector form was slightly
    // faster (native/map-germ-algorithms.md), so it is the default.
    if (p == n + 1 && (form_request == "scalar" || form_request == "both")) {
        try {
            const Basis minors0 = maximal_minors(c.f0, n);
            scalar_ok = grade_two(minors0, n);
            if (scalar_ok) deltas = maximal_minors(f, n);
            for (int x : c.d) shift += x;
            for (int x : c.w) shift -= x;
        } catch (const std::exception&) {
            scalar_ok = false;
        }
    }
    if (p == n + 1 && (form_request == "scalar" || form_request == "both")) result["grade_two"] = scalar_ok;
    bool use_vector = true, use_scalar = false;
    if (form_request == "scalar" || form_request == "both") {
        use_scalar = scalar_ok;
        use_vector = !scalar_ok || form_request == "both";
    }
    if (form_request == "vector") { use_vector = true; use_scalar = false; }
    result["form"] = use_vector && use_scalar ? "both" : use_scalar ? "scalar" : "vector";

    // For the scalar form, D(t) = sum_(q<=t) dim (theta/df0 R^n)_q = dim J0 in weights <= t + s.
    auto D_through = [&](int t) {
        long sum = 0;
        for (int q = c.pieces.first; q <= t && q <= Q0; ++q)
            sum += c.pieces.columns[q - c.pieces.first] - c.pieces.source[q - c.pieces.first];
        return sum;
    };
    const long D_scalar = D_through(Q0);
    if (use_scalar) {
        result["scalar_shift"] = shift;
        result["scalar_columns"] = Json::Int64(D_scalar);
    }

    const auto prime = screening_prime(f);
    long U = c.V0;
    std::string reason;
    try {
        t0 = Clock::now();
        const int dmax = *std::max_element(c.d.begin(), c.d.end());
        WMonomials M(c.w, Q0 + dmax, 8000000, guard);
        std::optional<WColumns> cols;
        if (use_vector) {
            cols.emplace(M, c.d, Q0, options.max_columns);
            if (cols->size() != c.pieces.C) throw std::logic_error("tm_init: column count differs from the graded pieces.");
        }
        std::optional<WMonomials> Ms;
        std::optional<WColumns> scols;
        if (use_scalar) {
            Ms.emplace(c.w, std::max(Q0 + shift, 0), 8000000, guard);
            scols.emplace(*Ms, std::vector<int>{0}, Q0 + shift, options.max_columns);
        }
        phases["setup_ms"] = ms_since(t0);

        // Modular ranks: rank_QQ >= rank_p gives an upper bound. The weight t
        // below which a non-pivot column (vector) or a corank of J0 (scalar)
        // remains modulo p decides where the exact rank is needed.
        std::optional<int> top_vector, top_scalar;
        long modular_vector = -1, modular_scalar = -1;
        if (prime) {
            t0 = Clock::now();
            try {
                nmod_init(&K::screen_modulus, *prime);
                if (use_vector) {
                    const auto st = vector_rank<Residue>(f, n, *cols, guard);
                    modular_vector = static_cast<long>(c.pieces.C) - static_cast<long>(st.rank);
                    top_vector = st.top;
                    result["modular_jacobian_rank"] = Json::UInt64(st.jacobian);
                    result["modular_top"] = st.top == std::numeric_limits<int>::min() ? Json::Value() : Json::Value(st.top);
                }
                if (use_scalar) {
                    const auto st = scalar_rank<Residue>(f, deltas, *scols, guard);
                    modular_scalar = D_scalar - static_cast<long>(st.rank);
                    // Last weight q with dim (J0)_(q+s) != number of modular pivots there.
                    int t = std::numeric_limits<int>::min();
                    for (int q = c.pieces.first; q <= Q0; ++q) {
                        const long j0 = c.pieces.columns[q - c.pieces.first] - c.pieces.source[q - c.pieces.first];
                        const int u = q + shift;
                        const long piv = u >= 0 && u < static_cast<int>(st.pivots.size()) ? st.pivots[u] : 0;
                        if (j0 != piv) t = q;
                    }
                    top_scalar = t;
                    result["modular_scalar_top"] = t == std::numeric_limits<int>::min() ? Json::Value() : Json::Value(t);
                }
                if (modular_vector >= 0 && modular_scalar >= 0 && modular_vector != modular_scalar)
                    result["modular_forms_differ"] = true;
                long modular = modular_vector >= 0 ? modular_vector : modular_scalar;
                if (modular_vector >= 0 && modular_scalar >= 0) modular = std::min(modular_vector, modular_scalar);
                result["modular_codimension"] = Json::Int64(modular);
                U = std::min(U, modular);
                result["upper_bound"] = Json::Int64(U);
            } catch (const K::UnluckyPrime&) {
                top_vector.reset();
                top_scalar.reset();
                modular_vector = modular_scalar = -1;
                result["modular_codimension"] = Json::Value();
            }
            phases["modular_ms"] = ms_since(t0);
        }
        if (U == 0) {
            // rank_QQ <= number of columns: a full modular rank is exact.
            result["value"] = "0";
            return finish("exact", "");
        }

        // The lifted dual certificate (vector form only).
        const bool lifted = (cert_request == "lifted" || (cert_request == "auto" && AUTO_LIFTED)) && use_vector
                            && !use_scalar && prime && modular_vector > 0 && modular_vector == U && top_vector
                            && *top_vector != std::numeric_limits<int>::min();
        result["certificate"] = lifted ? "lifted" : "prefix";
        if (lifted) {
            t0 = Clock::now();
            std::string why;
            Json::Value& info = result["lifted"] = Json::Value(Json::objectValue);
            const bool ok = lifted_certificate(f, n, M, c.d, *top_vector, modular_vector, *prime, options, guard, info,
                                               phases, why);
            phases["exact_ms"] = ms_since(t0);
            result["primes_used"] = info.get("primes_used", Json::Value());
            result["dual_generators"] = info.get("dual_generators", Json::Value());
            if (!ok) {
                result["value"] = Json::Value();
                result["upper_bound"] = Json::Int64(U);
                return finish("upper_bound", why + " f is A-finite and the codimension is at most " + std::to_string(U)
                                                 + ".");
            }
            result["value"] = std::to_string(modular_vector);
            result["upper_bound"] = Json::Int64(U);
            return finish("exact", "");
        }

        // Exact ranks over QQ. With A the generators at Q0 and A' those at t
        // (columns of weight <= t), every column above t is a modular pivot, so
        //   rank_QQ(A) >= rank_p(A) = rank_p(A') + #(columns above t)
        //             >= rank_QQ(A) - rank_QQ(A') + rank_p(A'),
        // and an exact codimension at t equal to the modular one at Q0 proves
        // rank_QQ(A') = rank_p(A'), hence rank_QQ(A) = rank_p(A). The scalar
        // form uses dim (J cap R_(>t+s) mod R_(>Q1)) = sum dim (J0)_u (in(J) = J0).
        // An unlucky prime only sends the calculation to Q0.
        long value = -1;
        Json::Value exact_info(Json::objectValue);
        auto vector_exact = [&]() -> long {
            const auto t1 = Clock::now();
            if (top_vector && *top_vector < Q0 && modular_vector >= 0) {
                const int t = *top_vector;
                exact_info["vector_prefix_weight"] = t;
                WColumns low(M, c.d, t, options.max_columns);
                const auto st = vector_rank<Rational>(f, n, low, guard);
                const long at_t = static_cast<long>(low.size()) - static_cast<long>(st.rank);
                exact_info["vector_prefix_weight"] = t;
                exact_info["vector_prefix_columns"] = Json::UInt64(low.size());
                exact_info["vector_prefix_codimension"] = Json::Int64(at_t);
                if (at_t == modular_vector) {
                    phases["exact_vector_ms"] = ms_since(t1);
                    return at_t;
                }
            }
            const auto st = vector_rank<Rational>(f, n, *cols, guard);
            exact_info["vector_full"] = true;
            phases["exact_vector_ms"] = ms_since(t1);
            return static_cast<long>(c.pieces.C) - static_cast<long>(st.rank);
        };
        auto scalar_exact = [&]() -> long {
            const auto t1 = Clock::now();
            if (top_scalar && *top_scalar < Q0 && modular_scalar >= 0) {
                const int t = *top_scalar;
                exact_info["scalar_prefix_weight"] = t;
                WColumns low(*Ms, std::vector<int>{0}, t + shift, options.max_columns);
                exact_info["scalar_prefix_columns"] = Json::UInt64(low.size());
                const auto st = scalar_rank<Rational>(f, deltas, low, guard);
                const long at_t = D_through(t) - static_cast<long>(st.rank);
                exact_info["scalar_prefix_weight"] = t;
                exact_info["scalar_prefix_columns"] = Json::UInt64(low.size());
                exact_info["scalar_prefix_codimension"] = Json::Int64(at_t);
                if (at_t == modular_scalar) {
                    phases["exact_scalar_ms"] = ms_since(t1);
                    return at_t;
                }
            }
            const auto st = scalar_rank<Rational>(f, deltas, *scols, guard);
            exact_info["scalar_full"] = true;
            phases["exact_scalar_ms"] = ms_since(t1);
            return D_scalar - static_cast<long>(st.rank);
        };
        t0 = Clock::now();
        try {
            if (use_scalar) {
                value = scalar_exact();
                result["scalar_value"] = Json::Int64(value);
            }
            if (use_vector) {
                const long vv = vector_exact();
                result["vector_value"] = Json::Int64(vv);
                if (value >= 0 && vv != value) {
                    result["forms_disagree"] = true;
                    result["exact"] = exact_info;
                    phases["exact_ms"] = ms_since(t0);
                    return finish("upper_bound", "The scalar and vector forms disagree (" + std::to_string(value) + " vs "
                                                 + std::to_string(vv) + "); neither value is reported.");
                }
                value = vv;
            }
        } catch (...) {
            result["exact"] = exact_info;
            phases["exact_ms"] = ms_since(t0);
            throw;
        }
        result["exact"] = exact_info;
        phases["exact_ms"] = ms_since(t0);
        if (value > U || value < 0)
            throw std::logic_error("tm_init: the exact codimension " + std::to_string(value)
                                   + " exceeds the certified upper bound " + std::to_string(U) + ".");
        result["value"] = std::to_string(value);
        result["upper_bound"] = Json::Int64(U);
        return finish("exact", "");
    } catch (const InitLimit& limit) {
        const bool lifting = guard.stage.rfind("lifted", 0) == 0;
        reason = "The exact rank stopped at " + limit.what + " (" + guard.stage + ", " + std::to_string(guard.progress)
                 + (lifting ? " primes" : " independent rows") + "); f is A-finite and the codimension is at most "
                 + std::to_string(U) + ".";
    } catch (const std::bad_alloc&) {
        reason = "Allocation failure in the exact rank; f is A-finite and the codimension is at most "
                 + std::to_string(U) + ".";
    }
    result["value"] = Json::Value();
    result["upper_bound"] = Json::Int64(U);
    return finish("upper_bound", reason);
}

}  // namespace atlas::local
