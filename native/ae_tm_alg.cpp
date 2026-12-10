// The ThomMather method AeAlg for the A_e-codimension of a map germ.
//
// This is a port of AeAlgCodim/AeAlgCore of AeAlg.lib (version 3) with the
// algebra data of FiniteMapAlg.lib (AlgData, AlgImprove, AlgRepr), for a
// regular source, coefficients in QQ and the default options: target
// filtration, budget K <= 40, steps K <- K + ceil(K/4) from K = 2, Krylov
// closure on the new vectors, modular guidance. It is independent of
// ae_codimension() and of ae_codimension_tm_filt().
//
// Notation: f = (f_1..f_p) : (QQ^n,0) -> (QQ^p,0), n <= p, O = QQ[[x]],
// R = QQ[[y_1..y_n]] acting on O through fhat = (f_1..f_n) (after a target
// permutation or linear change if needed), g_1..g_r the standard monomials of
// (fhat) for the local degree ordering ds, so O = R^r and theta(f) = O^p =
// F = R^(rp) (block l, basis j at position (l-1)r + j).
//
// 1. Choice of fhat (AeAlgCore): the first n components if they are finite
//    (vdim of a local standard basis >= 0); otherwise the finite n-subset of
//    least multiplicity (a permutation of the target); otherwise the same
//    pseudo-random integer matrices as AeAlg.lib (seed 12345, 20 tries).
// 2. Data (AlgData): a local standard basis of (fhat) with its expression in
//    fhat (Singular: liftstd in ds; here Mora's tangent cone algorithm with the
//    representations carried along), g = its standard monomials, and for every
//    border product u = x_i g_j not in g: c = the linear normal form of u on g
//    (reduction below m^c, m_x^c in (fhat)), and one Mora division of
//    w = u - c.g with unit: U w = sum_l fhat_l q_l exactly (checked), U(0) = 1.
//    Items: the matrices M_i of multiplication by x_i over R, and the inverses
//    U(M)^(-1) of the distinct units, every item truncated modulo m^degree.
// 3. Improvement (AlgImprove, the sweep): with the items correct modulo m^t,
//    rep(u) = c + U(M)^(-1) sum_l y_l rep(q_l) is correct modulo m^(t+1);
//    rep(x^a) = M_v rep(x^(a-e_v)) along shared paths (the first factor gives
//    a column, then matrix-vector products); an inverse is raised by Newton's
//    correction X + X(Id - U(M) X). The data are improved, never recomputed.
// 4. Tangent module (AlgRepr and AeAlgCore) at degree K: rep modulo m^K of
//    (df_l/dx_i) g_j (the generators of tf(theta_n), n*r vectors of F) and of
//    f_i g_j, i > n (the block diagonal matrices BF_i of multiplication by f_i);
//    e_l = the vector 1 in block l.
// 5. Certificate (AaCertStd, target filtration): W = T + m^K F with
//    T = R<tf generators, e_l>, closed under the BF_i by a Krylov iteration on
//    the new vectors only (AaClose). c_k = dim F/(T + m^k F). If c_(K-1) = c_K
//    then m^(K-1) F lies in T + m^K F and Nakayama over R gives the
//    codimension c_K.
// 6. Driver: K = 2, 3, 4, 5, 7, 9, 12, 15, 19, 24, 30, 38, 40; -2 (no answer)
//    if not certified at the budget. Modular guidance: the whole run modulo
//    536870879 gives K_p (skipped if a denominator of f is divisible by the
//    prime); a -2 there is the answer unless a coefficient of f vanishes
//    modulo the prime (then the run over QQ is unguided); otherwise the run
//    over QQ starts at K_p.
//
// Two implementations, chosen at run time (same values, same fields):
//  * ATLAS_TM_ALG_IMPL=old: the first port described below (staged exact
//    elimination at the modular K).
//  * default ("new"): every modular run certifies with SBModule, a truncated
//    module standard basis with lazy multiples (Atlas's jet_module.hpp
//    kernel rewritten here); over QQ the screened certificate (see
//    screened()): the exact data at the modular K reduced modulo the prime
//    and certified by SBModule, then the exact staged elimination only at
//    the smaller level d from which every column is a pivot modulo p; equal
//    counts prove the value over QQ, otherwise the old exact certificate
//    runs. ATLAS_TM_ALG_EXACT=sb uses SBModule over QQ for the exact count
//    (slower: monic rational rows), ATLAS_TM_ALG_NO_TAIL disables the tail
//    reduction of new heads, ATLAS_TM_ALG_DEBUG prints SB counters.
//
// Deviations (same mathematics, different work):
//  * The R-module computations (Singular: standard bases in QQ[y] with the
//    ordering dp of the truncated generators plus m^K F) are exact sparse
//    linear algebra in F/m^K F, as in AeAlg's own "m:la" measurement variant
//    (which uses dense matrices): the R-span of a vector is the span of its
//    monomial multiples, pivot at the lowest column (columns sorted by
//    degree). It is staged: first a reduced echelon form of
//    tf(theta_n) + m^K F (an R-module stable under the f_i), then the R-span
//    of the e_l and the Krylov rounds on normal forms modulo it, in a
//    fraction-free echelon form (shortest rows first). c_k is the number of
//    non-pivot columns of degree < k, so the test c_(K-1) = c_K is "every
//    column of degree K-1 is a pivot"; after a step of 1 Singular compares
//    with the previous vdim instead, which is the same number. When fhat is
//    not monomial the representations are dense in y and the elimination is
//    dense, where Singular's module standard bases stay small.
//  * The finiteness of f is decided by Atlas's dimension_at_point (Singular:
//    vdim of a standard basis); vdim of n-subsets by the Mora basis here.
//  * Not ported: the source filtration, the normal basis (AeAlgNormal), the
//    "check" option and the other measurement options.
//  * The sweep raises every item to the same precision t in sweep t (Singular
//    plans the least precision of every product from order bounds s(a)), and
//    the paths of products are memoised per sweep instead of a greedy Steiner
//    tree. The matrices obtained are the same (they are determined by g).

#include "ae_tm_alg.hpp"
#include "ae_tm_jets.hpp"
#include "local_dimension.hpp"

#include <flint/ulong_extras.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <type_traits>
#include <map>
#include <stdexcept>
#include <string>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace atlas::local {
namespace {

using namespace tm;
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

constexpr uint64_t PRIME = 536870879;  // the prime of AeAlg.lib's modular guidance

// ------------------------------------------------------------------ fields

struct FieldQ {
    using T = Q;
    static void from_mpq(T& r, const mpq_class& q) { fmpq_set_mpq(r.v, q.get_mpq_t()); }
    static void set_si(T& r, long v) { fmpq_set_si(r.v, v, 1); }
    static bool zero(const T& a) { return fmpq_is_zero(a.v); }
    static bool equal(const T& a, const T& b) { return fmpq_equal(a.v, b.v); }
    static void clear(T& r) { fmpq_zero(r.v); }
    static void add(T& r, const T& a, const T& b) { fmpq_add(r.v, a.v, b.v); }
    static void sub(T& r, const T& a, const T& b) { fmpq_sub(r.v, a.v, b.v); }
    static void mul(T& r, const T& a, const T& b) { fmpq_mul(r.v, a.v, b.v); }
    static void neg(T& r, const T& a) { fmpq_neg(r.v, a.v); }
    static void inv(T& r, const T& a) { fmpq_inv(r.v, a.v); }
    static void addmul(T& r, const T& a, const T& b) { fmpq_addmul(r.v, a.v, b.v); }
    static void submul(T& r, const T& a, const T& b) { fmpq_submul(r.v, a.v, b.v); }
};

struct FieldP {
    using T = uint64_t;  // in [0, PRIME)
    static void from_mpq(T& r, const mpq_class& q) {
        const uint64_t num = mpz_fdiv_ui(q.get_num_mpz_t(), PRIME);
        const uint64_t den = mpz_fdiv_ui(q.get_den_mpz_t(), PRIME);
        if (den == 0) throw std::logic_error("a denominator is divisible by the prime");
        r = num * n_invmod(den, PRIME) % PRIME;
    }
    static void set_si(T& r, long v) { long m = v % long(PRIME); r = uint64_t(m < 0 ? m + long(PRIME) : m); }
    static bool zero(const T& a) { return a == 0; }
    static bool equal(const T& a, const T& b) { return a == b; }
    static void clear(T& r) { r = 0; }
    static void add(T& r, const T& a, const T& b) { r = a + b; if (r >= PRIME) r -= PRIME; }
    static void sub(T& r, const T& a, const T& b) { r = a >= b ? a - b : a + PRIME - b; }
    static void mul(T& r, const T& a, const T& b) { r = a * b % PRIME; }
    static void neg(T& r, const T& a) { r = a ? PRIME - a : 0; }
    static void inv(T& r, const T& a) { r = n_invmod(a, PRIME); }
    static void addmul(T& r, const T& a, const T& b) { r = (r + a * b % PRIME) % PRIME; }
    static void submul(T& r, const T& a, const T& b) { const uint64_t t = a * b % PRIME; r = r >= t ? r - t : r + PRIME - t; }
};

// ------------------------------------------------ polynomials in the source

using Exps = std::vector<uint16_t>;

unsigned degree_of(const Exps& e) {
    unsigned d = 0;
    for (auto v : e) d += v;
    return d;
}

// The local degree ordering ds of Singular: lower degree first, ties by
// reverse lexicographic comparison as in dp.
bool ds_greater(const Exps& a, unsigned da, const Exps& b, unsigned db) {
    if (da != db) return da < db;
    for (size_t i = a.size(); i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i];
    return false;
}

struct DsOrder {
    bool operator()(const Exps& a, const Exps& b) const { return ds_greater(a, degree_of(a), b, degree_of(b)); }
};

bool divides(const Exps& a, const Exps& b) {
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] > b[i]) return false;
    return true;
}

template <class F>
struct XT {
    Exps e;
    unsigned deg;
    typename F::T c;
};
// Terms sorted by ds, the leading (largest) term first.
template <class F>
using XPoly = std::vector<XT<F>>;

template <class F>
void xnormalize(XPoly<F>& p) {
    std::sort(p.begin(), p.end(), [](const XT<F>& a, const XT<F>& b) { return ds_greater(a.e, a.deg, b.e, b.deg); });
    XPoly<F> out;
    out.reserve(p.size());
    for (auto& t : p) {
        if (!out.empty() && out.back().e == t.e) {
            F::add(out.back().c, out.back().c, t.c);
            continue;
        }
        if (!out.empty() && F::zero(out.back().c)) out.pop_back();
        out.push_back(std::move(t));
    }
    if (!out.empty() && F::zero(out.back().c)) out.pop_back();
    p.swap(out);
}

template <class F>
XPoly<F> xmono(const Exps& e, const typename F::T& c) {
    XPoly<F> p;
    if (!F::zero(c)) p.push_back({e, degree_of(e), c});
    return p;
}

template <class F>
XPoly<F> xmul_mono(const XPoly<F>& a, const Exps& b) {
    XPoly<F> out;
    out.reserve(a.size());
    const unsigned db = degree_of(b);
    for (const auto& t : a) {
        XT<F> s{t.e, t.deg + db, t.c};
        for (size_t i = 0; i < b.size(); ++i) s.e[i] = uint16_t(s.e[i] + b[i]);
        out.push_back(std::move(s));
    }
    return out;  // a monomial ordering: the order is kept
}

template <class F>
XPoly<F> xmul(const XPoly<F>& a, const XPoly<F>& b) {
    XPoly<F> out;
    out.reserve(a.size() * b.size());
    for (const auto& s : a)
        for (const auto& t : b) {
            XT<F> u{s.e, s.deg + t.deg, {}};
            for (size_t i = 0; i < u.e.size(); ++i) u.e[i] = uint16_t(u.e[i] + t.e[i]);
            F::mul(u.c, s.c, t.c);
            out.push_back(std::move(u));
        }
    xnormalize(out);
    return out;
}

// h := h - c * x^beta * t
template <class F>
void xaxpy(XPoly<F>& h, const typename F::T& c, const Exps& beta, const XPoly<F>& t) {
    if (t.empty() || F::zero(c)) return;
    const unsigned bd = degree_of(beta);
    XPoly<F> out;
    out.reserve(h.size() + t.size());
    size_t i = 0, j = 0;
    Exps e(beta.size());
    unsigned ed = 0;
    auto load = [&]() {
        if (j < t.size()) {
            for (size_t k = 0; k < e.size(); ++k) e[k] = uint16_t(t[j].e[k] + beta[k]);
            ed = t[j].deg + bd;
        }
    };
    load();
    while (i < h.size() || j < t.size()) {
        if (j == t.size() || (i < h.size() && ds_greater(h[i].e, h[i].deg, e, ed))) {
            out.push_back(std::move(h[i++]));
            continue;
        }
        if (i < h.size() && h[i].deg == ed && h[i].e == e) {
            F::submul(h[i].c, c, t[j].c);
            if (!F::zero(h[i].c)) out.push_back(std::move(h[i]));
            ++i;
        } else {
            XT<F> s{e, ed, {}};
            F::mul(s.c, c, t[j].c);
            F::neg(s.c, s.c);
            out.push_back(std::move(s));
        }
        ++j;
        load();
    }
    h.swap(out);
}

template <class F>
void xscale(XPoly<F>& h, const typename F::T& c) {
    for (auto& t : h) F::mul(t.c, t.c, c);
}

template <class F>
bool xequal(const XPoly<F>& a, const XPoly<F>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].e != b[i].e || !F::equal(a[i].c, b[i].c)) return false;
    return true;
}

template <class F>
XPoly<F> xderiv(const XPoly<F>& a, size_t i) {
    XPoly<F> out;
    for (const auto& t : a) {
        if (t.e[i] == 0) continue;
        XT<F> s{t.e, t.deg - 1, {}};
        typename F::T k;
        F::set_si(k, long(t.e[i]));
        F::mul(s.c, t.c, k);
        --s.e[i];
        if (!F::zero(s.c)) out.push_back(std::move(s));
    }
    xnormalize(out);
    return out;
}

template <class F>
XPoly<F> from_polynomial(const Polynomial& f, size_t n) {
    XPoly<F> out;
    for (const auto& [powers, coeff] : f) {
        if (coeff == 0) continue;
        XT<F> t{Exps(n), 0, {}};
        for (size_t i = 0; i < n; ++i) {
            if (powers[i] > 60000) throw SizeLimit("exponent too large");
            t.e[i] = uint16_t(powers[i].get_ui());
        }
        t.deg = degree_of(t.e);
        F::from_mpq(t.c, coeff);
        if (!F::zero(t.c)) out.push_back(std::move(t));
    }
    xnormalize(out);
    return out;
}

// ------------------------------------------- Mora's local standard bases

// An element h with its expression h = sum_k rep[k] * G_k (the last slot, when
// used, is the coefficient of the polynomial being divided).
template <class F>
struct MElem {
    XPoly<F> h;
    std::vector<XPoly<F>> rep;
    int ecart = 0;
};

template <class F>
int ecart_of(const XPoly<F>& h) {
    if (h.empty()) return 0;
    unsigned top = 0;
    for (const auto& t : h) top = std::max(top, t.deg);
    return int(top) - int(h.front().deg);
}

template <class F>
void make_monic(MElem<F>& m) {
    if (m.h.empty()) return;
    typename F::T c;
    F::inv(c, m.h.front().c);
    xscale(m.h, c);
    for (auto& r : m.rep) xscale(r, c);
}

struct WorkCounter {
    size_t steps = 0;
    void tick() {
        if (++steps > 20000000) throw SizeLimit("Mora's normal form did not finish within its work budget");
    }
};

// Mora's weak normal form (NFMora): reduce by the element of least ecart
// whose leading monomial divides; an element of larger ecart first adds h to
// the set of reducers.
template <class F>
void mora_nf(MElem<F>& h, std::vector<const MElem<F>*> T, WorkCounter& work) {
    std::deque<MElem<F>> extra;
    h.ecart = ecart_of(h.h);
    while (!h.h.empty()) {
        work.tick();
        const MElem<F>* best = nullptr;
        for (const auto* t : T)
            if (divides(t->h.front().e, h.h.front().e) && (!best || t->ecart < best->ecart)) best = t;
        if (!best) return;
        if (best->ecart > h.ecart) {
            extra.push_back(h);
            T.push_back(&extra.back());
        }
        typename F::T c;
        F::inv(c, best->h.front().c);
        F::mul(c, c, h.h.front().c);
        Exps beta = h.h.front().e;
        for (size_t i = 0; i < beta.size(); ++i) beta[i] = uint16_t(beta[i] - best->h.front().e[i]);
        xaxpy(h.h, c, beta, best->h);
        for (size_t k = 0; k < h.rep.size(); ++k) xaxpy(h.rep[k], c, beta, best->rep[k]);
        h.ecart = ecart_of(h.h);
    }
}

// A local standard basis of G (Mora's tangent cone algorithm), every element
// with its expression in G; slots = size of the expressions (>= G.size()).
template <class F>
std::vector<MElem<F>> mora_std(const std::vector<XPoly<F>>& G, size_t slots, WorkCounter& work) {
    std::vector<MElem<F>> S;
    typename F::T one;
    F::set_si(one, 1);
    for (size_t k = 0; k < G.size(); ++k) {
        if (G[k].empty()) continue;
        MElem<F> e;
        e.h = G[k];
        e.rep.assign(slots, {});
        e.rep[k] = xmono<F>(Exps(G[k].front().e.size()), one);
        make_monic(e);
        e.ecart = ecart_of(e.h);
        S.push_back(std::move(e));
    }
    std::vector<std::pair<size_t, size_t>> pairs;
    for (size_t j = 1; j < S.size(); ++j)
        for (size_t i = 0; i < j; ++i) pairs.push_back({i, j});
    auto lcm_degree = [&](const std::pair<size_t, size_t>& pr) {
        const Exps& a = S[pr.first].h.front().e;
        const Exps& b = S[pr.second].h.front().e;
        unsigned d = 0;
        for (size_t i = 0; i < a.size(); ++i) d += std::max(a[i], b[i]);
        return d;
    };
    while (!pairs.empty()) {
        size_t pick = 0;
        for (size_t k = 1; k < pairs.size(); ++k)
            if (lcm_degree(pairs[k]) < lcm_degree(pairs[pick])) pick = k;
        const auto pr = pairs[pick];
        pairs[pick] = pairs.back();
        pairs.pop_back();
        const MElem<F>& a = S[pr.first];
        const MElem<F>& b = S[pr.second];
        const Exps& la = a.h.front().e;
        const Exps& lb = b.h.front().e;
        Exps alpha(la.size()), beta(la.size());
        for (size_t i = 0; i < la.size(); ++i) {
            const uint16_t l = std::max(la[i], lb[i]);
            alpha[i] = uint16_t(l - la[i]);
            beta[i] = uint16_t(l - lb[i]);
        }
        MElem<F> s;
        s.h = xmul_mono(a.h, alpha);
        s.rep.resize(slots);
        for (size_t k = 0; k < slots; ++k) s.rep[k] = xmul_mono(a.rep[k], alpha);
        xaxpy(s.h, one, beta, b.h);
        for (size_t k = 0; k < slots; ++k) xaxpy(s.rep[k], one, beta, b.rep[k]);
        if (s.h.empty()) continue;
        std::vector<const MElem<F>*> T;
        for (const auto& e : S) T.push_back(&e);
        mora_nf(s, T, work);
        if (s.h.empty()) continue;
        make_monic(s);
        s.ecart = ecart_of(s.h);
        const size_t idx = S.size();
        S.push_back(std::move(s));
        for (size_t k = 0; k < idx; ++k) pairs.push_back({k, idx});
    }
    return S;
}

// The standard monomials of a local standard basis; false if infinitely many.
template <class F>
bool standard_monomials(const std::vector<MElem<F>>& S, size_t n, std::vector<Exps>& out) {
    out.clear();
    for (size_t i = 0; i < n; ++i) {
        bool pure = false;
        for (const auto& s : S) {
            const Exps& e = s.h.front().e;
            bool ok = e[i] > 0;
            for (size_t k = 0; k < n && ok; ++k)
                if (k != i && e[k] != 0) ok = false;
            if (ok) { pure = true; break; }
        }
        if (!pure) return false;
    }
    std::vector<Exps> level{Exps(n)};
    while (!level.empty()) {
        std::vector<Exps> kept;
        for (const auto& m : level) {
            bool in = false;
            for (const auto& s : S)
                if (divides(s.h.front().e, m)) { in = true; break; }
            if (!in) kept.push_back(m);
        }
        for (const auto& m : kept) out.push_back(m);
        // the next degree: multiples of kept monomials (standard monomials are
        // closed under division)
        std::map<Exps, char, DsOrder> next;
        for (const auto& m : kept)
            for (size_t i = 0; i < n; ++i) {
                Exps e = m;
                ++e[i];
                next.emplace(e, 0);
            }
        level.clear();
        for (const auto& [e, unused] : next) { (void)unused; level.push_back(e); }
    }
    std::sort(out.begin(), out.end(), DsOrder());
    return true;
}

// vdim(std(G)) in ds, -1 if not finite.
template <class F>
long local_vdim(const std::vector<XPoly<F>>& G, size_t n, WorkCounter& work) {
    for (const auto& g : G)
        if (!g.empty() && g.front().deg == 0) return 0;  // a unit
    auto S = mora_std(G, G.size(), work);
    if (S.empty()) return -1;
    std::vector<Exps> mons;
    if (!standard_monomials(S, n, mons)) return -1;
    return long(mons.size());
}

// ---------------------------------------- truncated power series in y

template <class F>
struct YT {
    Index m;
    typename F::T c;
};
template <class F>
using YPoly = std::vector<YT<F>>;  // sorted by monomial index (degree first)
template <class F>
using YVec = std::vector<YPoly<F>>;  // r entries
template <class F>
using YMat = std::vector<YPoly<F>>;  // r*r entries, row-major

template <class F>
class YAcc {
    std::vector<typename F::T> value_;
    std::vector<char> used_;
    std::vector<Index> touched_;
    void touch(Index i) {
        if (!used_[i]) { used_[i] = 1; touched_.push_back(i); }
    }
public:
    void ensure(size_t width) {
        if (value_.size() < width) { value_.resize(width); used_.resize(width, 0); }
    }
    void add(Index i, const typename F::T& a) { touch(i); F::add(value_[i], value_[i], a); }
    void addmul(Index i, const typename F::T& a, const typename F::T& b) { touch(i); F::addmul(value_[i], a, b); }
    YPoly<F> take() {
        std::sort(touched_.begin(), touched_.end());
        YPoly<F> out;
        out.reserve(touched_.size());
        for (Index i : touched_) {
            used_[i] = 0;
            if (!F::zero(value_[i])) {
                out.push_back({i, std::move(value_[i])});
            }
            F::clear(value_[i]);
        }
        touched_.clear();
        return out;
    }
};

// The terms of degree < t.
template <class F>
void ytrunc(YPoly<F>& p, unsigned t, const MonomialIndex& mons) {
    const size_t limit = mons.below(t);
    size_t k = 0;
    while (k < p.size() && p[k].m < limit) ++k;
    p.resize(k);
}

template <class F>
void ymul_into(YAcc<F>& acc, const YPoly<F>& a, const YPoly<F>& b, unsigned t, const MonomialIndex& mons) {
    for (const auto& s : a) {
        const unsigned ds = mons.degree(s.m);
        if (ds >= t) break;
        for (const auto& u : b) {
            if (ds + mons.degree(u.m) >= t) break;
            acc.addmul(mons.product(s.m, u.m), s.c, u.c);
        }
    }
}

template <class F>
YVec<F> matvec(const YMat<F>& M, const YVec<F>& v, size_t r, unsigned t, const MonomialIndex& mons, YAcc<F>& acc) {
    YVec<F> out(r);
    for (size_t a = 0; a < r; ++a) {
        for (size_t b = 0; b < r; ++b)
            if (!v[b].empty() && !M[a * r + b].empty()) ymul_into(acc, M[a * r + b], v[b], t, mons);
        out[a] = acc.take();
    }
    return out;
}

template <class F>
YMat<F> matmul(const YMat<F>& A, const YMat<F>& B, size_t r, unsigned t, const MonomialIndex& mons, YAcc<F>& acc) {
    YMat<F> C(r * r);
    for (size_t a = 0; a < r; ++a)
        for (size_t b = 0; b < r; ++b) {
            for (size_t k = 0; k < r; ++k)
                if (!A[a * r + k].empty() && !B[k * r + b].empty()) ymul_into(acc, A[a * r + k], B[k * r + b], t, mons);
            C[a * r + b] = acc.take();
        }
    return C;
}

// The inverse of the constant part of W (Gauss-Jordan over the field).
template <class F>
YMat<F> constant_inverse(const YMat<F>& W, size_t r) {
    std::vector<typename F::T> A(r * r), X(r * r);
    for (size_t a = 0; a < r; ++a) {
        F::set_si(X[a * r + a], 1);
        for (size_t b = 0; b < r; ++b) {
            const auto& p = W[a * r + b];
            if (!p.empty() && p.front().m == 0) A[a * r + b] = p.front().c;
        }
    }
    for (size_t col = 0; col < r; ++col) {
        size_t piv = col;
        while (piv < r && F::zero(A[piv * r + col])) ++piv;
        if (piv == r) throw std::logic_error("AeAlg: U(M) is not invertible modulo m");
        if (piv != col)
            for (size_t b = 0; b < r; ++b) {
                std::swap(A[piv * r + b], A[col * r + b]);
                std::swap(X[piv * r + b], X[col * r + b]);
            }
        typename F::T inv;
        F::inv(inv, A[col * r + col]);
        for (size_t b = 0; b < r; ++b) {
            F::mul(A[col * r + b], A[col * r + b], inv);
            F::mul(X[col * r + b], X[col * r + b], inv);
        }
        for (size_t a = 0; a < r; ++a) {
            if (a == col || F::zero(A[a * r + col])) continue;
            const typename F::T k = A[a * r + col];
            for (size_t b = 0; b < r; ++b) {
                F::submul(A[a * r + b], k, A[col * r + b]);
                F::submul(X[a * r + b], k, X[col * r + b]);
            }
        }
    }
    YMat<F> out(r * r);
    for (size_t k = 0; k < r * r; ++k)
        if (!F::zero(X[k])) out[k].push_back({0, X[k]});
    return out;
}

// --------------------------------------------------------------- the data

template <class F>
struct Border {
    size_t i, j;                       // u = x_i g_j
    std::vector<typename F::T> cvec;   // linear normal form of u on g
    std::vector<XPoly<F>> q;           // U (u - c.g) = sum_l fhat_l q_l
    long unit = -1;                    // index of the distinct unit U, -1 if U = 1
};

template <class F>
struct AlgData {
    size_t n = 0, r = 0, idx1 = 0;
    unsigned c = 0;                    // m_x^c lies in (fhat)
    std::vector<Exps> g;
    std::map<Exps, size_t> gidx;
    std::vector<Border<F>> borders;
    std::vector<XPoly<F>> units;
    std::vector<std::vector<XPoly<F>>> unit_g;  // units[u] * g_l
    // items: M_i (multiplication by x_i) and the inverses V_u = U_u(M)^(-1)
    std::vector<YMat<F>> M;
    unsigned degM = 0;
    std::vector<YMat<F>> V;
    std::vector<unsigned> degV;
};

// The linear normal form of u onto the standard monomials: reduction of every
// non-standard term of degree < c (FaNF: reduce_bound below m^c).
template <class F>
std::vector<typename F::T> linear_normal_form(const Exps& u, const std::vector<MElem<F>>& S, const AlgData<F>& D) {
    std::vector<typename F::T> out(D.r);
    std::map<Exps, typename F::T, DsOrder> work;
    typename F::T one;
    F::set_si(one, 1);
    work.emplace(u, one);
    while (!work.empty()) {
        auto it = work.begin();
        const Exps a = it->first;
        const typename F::T coeff = it->second;
        work.erase(it);
        if (F::zero(coeff)) continue;
        if (degree_of(a) >= D.c) break;  // ds: every later term has degree >= c
        auto gi = D.gidx.find(a);
        if (gi != D.gidx.end()) { F::add(out[gi->second], out[gi->second], coeff); continue; }
        const MElem<F>* s = nullptr;
        for (const auto& e : S)
            if (divides(e.h.front().e, a)) { s = &e; break; }
        if (!s) throw std::logic_error("AeAlg: a monomial is neither standard nor a leading monomial multiple");
        typename F::T k;
        F::inv(k, s->h.front().c);
        F::mul(k, k, coeff);
        for (size_t t = 1; t < s->h.size(); ++t) {
            Exps b = s->h[t].e;
            for (size_t i = 0; i < b.size(); ++i) b[i] = uint16_t(b[i] + a[i] - s->h.front().e[i]);
            if (degree_of(b) >= D.c) continue;
            auto [pos, fresh] = work.emplace(b, typename F::T());
            (void)fresh;
            F::submul(pos->second, k, s->h[t].c);
        }
    }
    return out;
}

// AlgData: the local standard basis, g, and the division data of the border
// products. Throws std::runtime_error if fhat is not finite.
template <class F>
AlgData<F> alg_data(const std::vector<XPoly<F>>& fhat, size_t n, WorkCounter& work) {
    AlgData<F> D;
    D.n = n;
    const auto S = mora_std(fhat, n + 1, work);
    if (S.empty() || !standard_monomials(S, n, D.g)) throw std::runtime_error("fhat is not finite");
    D.r = D.g.size();
    for (size_t j = 0; j < D.r; ++j) {
        D.gidx[D.g[j]] = j;
        D.c = std::max(D.c, degree_of(D.g[j]) + 1);
    }
    D.idx1 = D.gidx.at(Exps(n));
    std::vector<const MElem<F>*> T;
    for (const auto& e : S) T.push_back(&e);
    typename F::T one;
    F::set_si(one, 1);
    D.M.assign(n, YMat<F>(D.r * D.r));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < D.r; ++j) {
            Exps u = D.g[j];
            ++u[i];
            auto link = D.gidx.find(u);
            if (link != D.gidx.end()) {
                D.M[i][link->second * D.r + j].push_back({0, one});  // x_i g_j = g_l, exact
                continue;
            }
            Border<F> b;
            b.i = i;
            b.j = j;
            b.cvec = linear_normal_form(u, S, D);
            // w = u - c.g, one Mora division with unit: U w = sum_l fhat_l q_l
            XPoly<F> w = xmono<F>(u, one);
            for (size_t l = 0; l < D.r; ++l)
                if (!F::zero(b.cvec[l])) xaxpy(w, b.cvec[l], Exps(n), xmono<F>(D.g[l], one));
            b.q.assign(n, {});
            if (!w.empty()) {
                MElem<F> h;
                h.h = w;
                h.rep.assign(n + 1, {});
                h.rep[n] = xmono<F>(Exps(n), one);
                mora_nf(h, T, work);
                if (!h.h.empty()) throw std::logic_error("AeAlg: the division of u - c.g has a nonzero remainder");
                XPoly<F> U = h.rep[n];
                if (U.empty() || U.front().deg != 0) throw std::logic_error("AeAlg: the factor of the division is not a unit");
                typename F::T k;
                F::inv(k, U.front().c);
                xscale(U, k);
                F::neg(k, k);
                for (size_t l = 0; l < n; ++l) { b.q[l] = h.rep[l]; xscale(b.q[l], k); }
                // the identity U w = sum fhat_l q_l, exactly
                XPoly<F> lhs = xmul(U, w);
                XPoly<F> rhs;
                for (size_t l = 0; l < n; ++l) {
                    XPoly<F> t = xmul(fhat[l], b.q[l]);
                    for (auto& term : t) rhs.push_back(std::move(term));
                }
                xnormalize(rhs);
                if (!xequal(lhs, rhs)) throw std::logic_error("AeAlg: the division identity fails");
                if (!(U.size() == 1 && U.front().deg == 0)) {
                    long found = -1;
                    for (size_t k2 = 0; k2 < D.units.size(); ++k2)
                        if (xequal(D.units[k2], U)) { found = long(k2); break; }
                    if (found < 0) { found = long(D.units.size()); D.units.push_back(U); }
                    b.unit = found;
                }
            }
            D.borders.push_back(std::move(b));
        }
    for (const auto& U : D.units) {
        std::vector<XPoly<F>> ug;
        for (const auto& gl : D.g) ug.push_back(xmul_mono(U, gl));
        D.unit_g.push_back(std::move(ug));
    }
    D.V.assign(D.units.size(), YMat<F>(D.r * D.r));
    D.degV.assign(D.units.size(), 0);
    return D;
}

// rep(x^a) modulo m^t from the matrices M_i (correct modulo m^t): the vector
// of g = 1, then one product per variable along paths shared by memoisation.
template <class F>
class Representation {
    const AlgData<F>& D_;
    const MonomialIndex& mons_;
    unsigned t_;
    YAcc<F>& acc_;
    struct Entry {
        YVec<F> v;
        long unit = -1;  // the vector is e_unit (exact)
    };
    std::map<Exps, Entry> memo_;

public:
    Representation(const AlgData<F>& D, const MonomialIndex& mons, unsigned t, YAcc<F>& acc)
        : D_(D), mons_(mons), t_(t), acc_(acc) {}

    const Entry& get(const Exps& a) {
        auto it = memo_.find(a);
        if (it != memo_.end()) return it->second;
        Entry e;
        auto gi = D_.gidx.find(a);
        if (gi != D_.gidx.end()) {
            e.unit = long(gi->second);
            e.v.assign(D_.r, {});
            if (t_ > 0) {
                typename F::T one;
                F::set_si(one, 1);
                e.v[gi->second].push_back({0, one});
            }
            return memo_.emplace(a, std::move(e)).first->second;
        }
        // the factor: a variable whose quotient is known, else the last one
        size_t v = a.size();
        for (size_t i = 0; i < a.size() && v == a.size(); ++i) {
            if (a[i] == 0) continue;
            Exps b = a;
            --b[i];
            if (memo_.count(b) || D_.gidx.count(b)) v = i;
        }
        if (v == a.size())
            for (size_t i = a.size(); i-- > 0;)
                if (a[i] > 0) { v = i; break; }
        Exps b = a;
        --b[v];
        const Entry& parent = get(b);
        const YMat<F>& Mv = D_.M[v];
        const size_t r = D_.r;
        if (parent.unit >= 0) {
            e.v.resize(r);
            for (size_t k = 0; k < r; ++k) {
                e.v[k] = Mv[k * r + size_t(parent.unit)];
                ytrunc(e.v[k], t_, mons_);
            }
        } else {
            e.v = matvec(Mv, parent.v, r, t_, mons_, acc_);
        }
        return memo_.emplace(a, std::move(e)).first->second;
    }

    YVec<F> of_poly(const XPoly<F>& h) {
        std::vector<std::pair<const Entry*, const typename F::T*>> parts;
        for (const auto& term : h) parts.push_back({&get(term.e), &term.c});
        YVec<F> out(D_.r);
        for (size_t k = 0; k < D_.r; ++k) {
            for (const auto& [e, c] : parts)
                for (const auto& s : e->v[k]) acc_.addmul(s.m, s.c, *c);
            out[k] = acc_.take();
        }
        return out;
    }
};

// Newton's correction: X correct modulo m^p to U(M)^(-1), W = U(M) modulo m^d.
template <class F>
void raise_inverse(YMat<F>& X, unsigned& p, unsigned d, const YMat<F>& W, size_t r, const MonomialIndex& mons,
                   YAcc<F>& acc) {
    if (d <= p) return;
    if (p == 0) {
        X = constant_inverse(W, r);
        p = 1;
    }
    typename F::T one;
    F::set_si(one, 1);
    while (p < d) {
        const unsigned p2 = std::min(2 * p, d);
        YMat<F> WX = matmul(W, X, r, p2, mons, acc);
        YMat<F> Rr(r * r);
        for (size_t a = 0; a < r; ++a)
            for (size_t b = 0; b < r; ++b) {
                if (a == b) acc.add(0, one);
                typename F::T m1;
                F::set_si(m1, -1);
                for (const auto& s : WX[a * r + b]) acc.addmul(s.m, s.c, m1);
                Rr[a * r + b] = acc.take();
            }
        YMat<F> Xl = X;
        for (auto& e : Xl) ytrunc(e, p2 - p, mons);
        YMat<F> corr = matmul(Xl, Rr, r, p2, mons, acc);
        for (size_t k = 0; k < r * r; ++k) {
            for (const auto& s : X[k]) acc.add(s.m, s.c);
            for (const auto& s : corr[k]) acc.add(s.m, s.c);
            X[k] = acc.take();
        }
        p = p2;
    }
}

// One sweep: the items correct modulo m^t give the border columns modulo
// m^(t+1): rep(u) = c + U(M)^(-1) sum_l y_l rep(q_l).
template <class F>
void sweep(AlgData<F>& D, const MonomialIndex& mons, YAcc<F>& acc) {
    const unsigned t = D.degM;
    const size_t r = D.r, n = D.n;
    Representation<F> rep(D, mons, t, acc);
    if (t > 0)
        for (size_t u = 0; u < D.units.size(); ++u) {
            YMat<F> W(r * r);
            for (size_t l = 0; l < r; ++l) {
                YVec<F> col = rep.of_poly(D.unit_g[u][l]);
                for (size_t k = 0; k < r; ++k) W[k * r + l] = std::move(col[k]);
            }
            raise_inverse(D.V[u], D.degV[u], t, W, r, mons, acc);
        }
    std::vector<YVec<F>> cols;
    cols.reserve(D.borders.size());
    for (const auto& b : D.borders) {
        YVec<F> vq(r);
        if (t > 0) {
            for (size_t l = 0; l < n; ++l) {
                if (b.q[l].empty()) continue;
                YVec<F> rq = rep.of_poly(b.q[l]);
                for (size_t k = 0; k < r; ++k) {
                    for (const auto& s : vq[k]) acc.add(s.m, s.c);
                    for (const auto& s : rq[k]) {
                        if (mons.degree(s.m) + 1 >= t + 1) break;
                        acc.add(mons.shift(s.m, unsigned(l)), s.c);
                    }
                    vq[k] = acc.take();
                }
            }
            if (b.unit >= 0) vq = matvec(D.V[size_t(b.unit)], vq, r, t + 1, mons, acc);
        }
        for (size_t k = 0; k < r; ++k)
            if (!F::zero(b.cvec[k])) {
                acc.add(0, b.cvec[k]);
                for (const auto& s : vq[k]) acc.add(s.m, s.c);
                vq[k] = acc.take();
            }
        cols.push_back(std::move(vq));
    }
    for (size_t k2 = 0; k2 < D.borders.size(); ++k2) {
        const auto& b = D.borders[k2];
        for (size_t k = 0; k < r; ++k) D.M[b.i][k * r + b.j] = std::move(cols[k2][k]);
    }
    D.degM = t + 1;
}

// ----------------------------------------------------- the certificate

struct PTerm {
    Index col;
    uint64_t value;
};
using PRow = std::vector<PTerm>;

// Semi-echelon form modulo the prime, pivot = lowest column, monic rows.
class PEchelon {
    std::vector<PRow> rows_;
    size_t rank_ = 0;
    PRow scratch_;
public:
    explicit PEchelon(size_t width) : rows_(width) {}
    size_t rank() const { return rank_; }
    bool is_pivot(Index c) const { return !rows_[c].empty(); }
    bool insert(PRow r) {
        while (!r.empty()) {
            const Index p = r.front().col;
            if (rows_[p].empty()) {
                const uint64_t inv = n_invmod(r.front().value, PRIME);
                if (inv != 1)
                    for (auto& t : r) t.value = t.value * inv % PRIME;
                rows_[p] = std::move(r);
                ++rank_;
                return true;
            }
            const PRow& b = rows_[p];
            const uint64_t lc = r.front().value;
            scratch_.clear();
            scratch_.reserve(r.size() + b.size());
            size_t i = 1, j = 1;
            while (i < r.size() || j < b.size()) {
                if (j == b.size() || (i < r.size() && r[i].col < b[j].col)) { scratch_.push_back(r[i++]); continue; }
                const uint64_t sub = lc * b[j].value % PRIME;
                if (i < r.size() && r[i].col == b[j].col) {
                    const uint64_t v = r[i].value >= sub ? r[i].value - sub : r[i].value + PRIME - sub;
                    if (v) scratch_.push_back({r[i].col, v});
                    ++i;
                } else {
                    scratch_.push_back({b[j].col, sub ? PRIME - sub : 0});
                }
                ++j;
            }
            r.swap(scratch_);
        }
        return false;
    }
};

template <class F>
struct CertTraits;

template <>
struct CertTraits<FieldQ> {
    using Row = ZRow;
    using Ech = ZEchelon;
    static Row make(YPoly<FieldQ>&& v) {
        tm::Row tmp;
        tmp.reserve(v.size());
        for (auto& t : v) tmp.push_back({t.m, std::move(t.c)});
        return integer_row(tmp);
    }
};

template <>
struct CertTraits<FieldP> {
    using Row = PRow;
    using Ech = PEchelon;
    static Row make(YPoly<FieldP>&& v) {
        Row out;
        out.reserve(v.size());
        for (auto& t : v) out.push_back({t.m, t.c});
        return out;
    }
};

// Semi-echelon form over the field of the run, pivot = lowest column, monic
// rows (tm::Echelon for any field): used for the R-module tf(theta_n) + m^K F,
// whose normal forms carry the rest of the computation.
template <class F>
class FEchelon {
    std::vector<YPoly<F>> rows_;
    std::vector<Index> pivots_;
    YPoly<F> scratch_;
    bool reduced_ = false;

    // r := r - r[0] * basis, without the leading term
    void reduce_lead(YPoly<F>& r, const YPoly<F>& basis) {
        scratch_.clear();
        if (basis.size() == 1) {
            for (size_t i = 1; i < r.size(); ++i) scratch_.push_back(std::move(r[i]));
            r.swap(scratch_);
            return;
        }
        const typename F::T lc = r.front().c;
        scratch_.reserve(r.size() + basis.size());
        size_t i = 1, j = 1;
        while (i < r.size() || j < basis.size()) {
            if (j == basis.size() || (i < r.size() && r[i].m < basis[j].m)) { scratch_.push_back(std::move(r[i++])); continue; }
            if (i < r.size() && r[i].m == basis[j].m) {
                F::submul(r[i].c, lc, basis[j].c);
                if (!F::zero(r[i].c)) scratch_.push_back(std::move(r[i]));
                ++i;
            } else {
                YT<F> t{basis[j].m, {}};
                F::mul(t.c, lc, basis[j].c);
                F::neg(t.c, t.c);
                scratch_.push_back(std::move(t));
            }
            ++j;
        }
        r.swap(scratch_);
    }

public:
    explicit FEchelon(size_t width) : rows_(width) {}
    size_t rank() const { return pivots_.size(); }
    bool is_pivot(Index c) const { return !rows_[c].empty(); }

    bool insert(YPoly<F> r) {
        while (!r.empty()) {
            const Index p = r.front().m;
            if (rows_[p].empty()) {
                typename F::T inv;
                F::inv(inv, r.front().c);
                for (auto& t : r) F::mul(t.c, t.c, inv);
                rows_[p] = std::move(r);
                pivots_.push_back(p);
                reduced_ = false;
                return true;
            }
            reduce_lead(r, rows_[p]);
        }
        return false;
    }

    // Every pivot row becomes zero on the other pivot columns.
    void make_reduced(YAcc<F>& acc) {
        std::vector<Index> order = pivots_;
        std::sort(order.begin(), order.end(), std::greater<Index>());
        for (Index p : order) {
            YPoly<F>& r = rows_[p];
            bool clean = true;
            for (size_t i = 1; i < r.size(); ++i) if (!rows_[r[i].m].empty()) { clean = false; break; }
            if (clean) continue;
            for (size_t i = 1; i < r.size(); ++i) {
                const YPoly<F>& b = rows_[r[i].m];
                if (b.empty()) { acc.add(r[i].m, r[i].c); continue; }
                for (size_t k = 1; k < b.size(); ++k) {
                    typename F::T m;
                    F::neg(m, r[i].c);
                    acc.addmul(b[k].m, m, b[k].c);
                }
            }
            YPoly<F> tail = acc.take();
            YPoly<F> out;
            out.reserve(tail.size() + 1);
            out.push_back(std::move(r.front()));
            for (auto& t : tail) out.push_back(std::move(t));
            r.swap(out);
        }
        reduced_ = true;
    }

    // The normal form modulo the row span, on non-pivot columns.
    YPoly<F> remainder(const YPoly<F>& r, YAcc<F>& acc) const {
        if (!reduced_) throw std::logic_error("remainder needs a reduced echelon form");
        typename F::T m;
        for (const auto& t : r) {
            const YPoly<F>& b = rows_[t.m];
            if (b.empty()) { acc.add(t.m, t.c); continue; }
            F::neg(m, t.c);
            for (size_t k = 1; k < b.size(); ++k) acc.addmul(b[k].m, m, b[k].c);
        }
        return acc.take();
    }
};

struct CertResult {
    bool ok = false;
    size_t c = 0;
    size_t rank = 0;         // rank of W modulo m^K F
    size_t quotient = 0;     // dim F/(tf + m^K F)
    size_t rounds = 0;
    size_t new_vectors = 0;
    double ms_span = 0, ms_closure = 0;  // tf part; e_l and Krylov part
};

// W = tf + R<e_l> + m^K F, closed under the BF_i (Krylov on the new vectors),
// in F/m^K F. tf + m^K F is an R-module stable under the BF_i (tf(theta_n) is
// an O_n-module), so it is put in reduced echelon form first, and the rest is
// computed on normal forms modulo it: y_l and BF_i act on them, and the
// normal forms of the R-span of a vector are those of its monomial multiples,
// each one from a divisor's (nf(y_l v) = nf(y_l nf(v))).
template <class F>
CertResult certificate(const std::vector<YPoly<F>>& tangent, const std::vector<YMat<F>>& BF, size_t r, size_t p,
                       size_t idx1, unsigned K, const MonomialIndex& mons, YAcc<F>& acc) {
    using Tr = CertTraits<F>;
    const size_t rp = r * p;
    const size_t nm = mons.size();
    const size_t N = nm * rp;
    acc.ensure(N);
    CertResult res;
    auto t0 = Clock::now();

    // 1. tf + m^K F: the monomial multiples of the tf generators.
    FEchelon<F> tf(N);
    {
        std::vector<const YPoly<F>*> gens;
        for (const auto& v : tangent) if (!v.empty()) gens.push_back(&v);
        std::stable_sort(gens.begin(), gens.end(), [](const YPoly<F>* a, const YPoly<F>* b) { return a->size() < b->size(); });
        std::vector<YPoly<F>> rows;
        for (Index b = 0; b < nm; ++b)
            for (const YPoly<F>* v : gens) {
                if (mons.degree(b) + mons.degree(Index(v->front().m / rp)) >= K) continue;
                YPoly<F> row;
                row.reserve(v->size());
                for (const auto& t : *v) {
                    const Index m = mons.product(Index(t.m / rp), b);
                    if (m == missing) break;
                    row.push_back({Index(m * rp + t.m % rp), t.c});
                }
                rows.push_back(std::move(row));
            }
        std::stable_sort(rows.begin(), rows.end(), [](const YPoly<F>& a, const YPoly<F>& b) { return a.size() < b.size(); });
        for (auto& row : rows) tf.insert(std::move(row));
        tf.make_reduced(acc);
    }
    std::vector<Index> position(N, missing);
    std::vector<Index> column;  // position -> column
    for (Index c = 0; c < N; ++c)
        if (!tf.is_pivot(c)) { position[c] = Index(column.size()); column.push_back(c); }
    res.quotient = column.size();
    res.ms_span = ms_since(t0);
    t0 = Clock::now();

    // 2. Normal forms (on the columns of the quotient) and their echelon form.
    typename Tr::Ech ech(column.size());
    auto insert_nf = [&](const YPoly<F>& v) {
        YPoly<F> pos;
        pos.reserve(v.size());
        for (const auto& t : v) pos.push_back({position[t.m], t.c});
        return ech.insert(Tr::make(std::move(pos)));
    };
    auto shift_nf = [&](const YPoly<F>& v, unsigned l) {
        YPoly<F> row;
        row.reserve(v.size());
        for (const auto& t : v) {
            const Index m = mons.shift(Index(t.m / rp), l);
            if (m == missing) break;
            row.push_back({Index(m * rp + t.m % rp), t.c});
        }
        return tf.remainder(row, acc);
    };
    // The R-span of nf vectors already found independent (multiplier b = 0
    // inserted by the caller): nf(y^b v) from nf(y^(b - e_l) v); zero if a
    // divisor's normal form is zero (y^b v then lies in tf + m^K F). The rows
    // go into the fraction-free echelon shortest first (1.5 times faster on
    // (x2,y3,(x+y)^11+(x+y)^13) than by multiplier; monic rational rows were
    // 10 times slower).
    const unsigned n = mons.width();
    auto add_span = [&](const std::vector<YPoly<F>>& vs) {
        std::vector<YPoly<F>> pending;
        for (const YPoly<F>& v : vs) {
            std::vector<YPoly<F>> nf(nm);
            std::vector<char> zero(nm, 1);
            nf[0] = v;
            zero[0] = 0;
            std::vector<unsigned> e(n);
            for (Index b = 1; b < nm; ++b) {
                const uint16_t* x = mons.exponents(b);
                long from = -1;
                unsigned via = 0;
                bool dead = false;
                for (unsigned l = 0; l < n && !dead; ++l) {
                    if (x[l] == 0) continue;
                    for (unsigned i = 0; i < n; ++i) e[i] = x[i];
                    --e[l];
                    const Index d = mons.rank(e.data());
                    if (zero[d]) dead = true;
                    else if (from < 0) { from = long(d); via = l; }
                }
                if (dead || from < 0) continue;
                nf[b] = shift_nf(nf[size_t(from)], via);
                if (nf[b].empty()) continue;
                zero[b] = 0;
                pending.push_back(nf[b]);
            }
        }
        std::stable_sort(pending.begin(), pending.end(), [](const YPoly<F>& a, const YPoly<F>& b) { return a.size() < b.size(); });
        for (const auto& v : pending) insert_nf(v);
    };

    typename F::T one;
    F::set_si(one, 1);
    std::vector<YPoly<F>> nw;
    for (size_t l = 0; l < p; ++l) {
        YPoly<F> e;
        e.push_back({Index(l * r + idx1), one});
        YPoly<F> v = tf.remainder(e, acc);
        if (!v.empty() && insert_nf(v)) nw.push_back(std::move(v));
    }
    add_span(nw);
    while (!BF.empty() && !nw.empty()) {
        ++res.rounds;
        std::vector<YPoly<F>> cand;
        for (const auto& Fi : BF)
            for (const YPoly<F>& v : nw) {
                for (const auto& t : v) {
                    const Index mon = Index(t.m / rp);
                    const unsigned dm = mons.degree(mon);
                    const size_t comp = t.m % rp, l = comp / r, j = comp % r;
                    for (size_t k = 0; k < r; ++k)
                        for (const auto& s : Fi[k * r + j]) {
                            if (dm + mons.degree(s.m) >= K) break;
                            acc.addmul(Index(mons.product(mon, s.m) * rp + l * r + k), s.c, t.c);
                        }
                }
                YPoly<F> row = tf.remainder(acc.take(), acc);
                if (!row.empty()) cand.push_back(std::move(row));
            }
        std::stable_sort(cand.begin(), cand.end(), [](const YPoly<F>& a, const YPoly<F>& b) { return a.size() < b.size(); });
        std::vector<YPoly<F>> fresh;
        for (auto& v : cand)
            if (insert_nf(v)) fresh.push_back(std::move(v));
        add_span(fresh);
        nw.swap(fresh);
        res.new_vectors += nw.size();
    }
    res.ms_closure = ms_since(t0);
    res.rank = tf.rank() + ech.rank();
    res.c = column.size() - ech.rank();
    // c_(K-1) = c_K iff every column of degree K-1 is a pivot of W.
    res.ok = true;
    for (size_t col = mons.below(K - 1) * rp; col < N && res.ok; ++col)
        if (!tf.is_pivot(Index(col)) && !ech.is_pivot(position[col])) res.ok = false;
    return res;
}

// ------------------------------- the new certificate (module standard basis)
//
// W = tf + R<e_l> + m^K F, closed under the BF_i, is computed as a truncated
// module standard basis over R = QQ[y_1..y_n]/m^K in F/m^K F = R^(rp)
// (Atlas's Echelon::standard_basis of native/jet_module.hpp, rewritten for the
// column numbering m*rp + position of this file and with its own limits). The
// order is the column order: lower monomial number (degree first, then
// lexicographic) first, then position; it is compatible with multiplication
// by monomials, so the leading (lowest) column of y^b v is y^b times that of
// v, or v y^b = 0 in the truncation. A row that enters with a new head covers
// its whole monomial cone: the multiples are recorded as (head, monomial)
// recipes and materialised only when a reduction needs them. S-rows only
// between heads in the same position (Buchberger's criterion for submodules
// of a free module; the generators y^b e_k of m^K F are implicit: a multiple
// beyond the truncation is zero). Every recorded pivot is the leading column
// of an element of W, so the pivot set is contained in the set of leading
// columns of W; Buchberger's criterion gives equality. Then dim F/(W + m^k F)
// = number of columns of degree < k that are not pivots.
//
// The closure under the BF_i (multiplication by the components f_i, i > n):
// W is the R-module generated by tf (an O_n-module, stable under the BF_i),
// the e_l and the vectors added by the closure, so it is closed under the BF_i
// iff BF_i g lies in W for every added generator g. Each image is reduced to
// zero (it lies in W) or enters as a new generator.
template <class F>
class SBModule {
    const MonomialIndex& mons_;
    const size_t rp_;
    const unsigned K_;
    std::vector<YPoly<F>> rows_;
    struct Mult { Index head = missing, factor = 0; };
    std::vector<Mult> mult_;
    std::vector<char> owned_;
    size_t owned_count_ = 0;
    std::vector<Index> heads_;
    // pending S-pairs by degree of the common multiple
    std::vector<std::vector<std::pair<Index, Index>>> pairs_;
    size_t pending_ = 0;
    YPoly<F> scratch_;
    size_t work_ = 0;
    size_t max_work_;
    size_t max_resident_;
    bool tail_reduce_ = !std::getenv("ATLAS_TM_ALG_NO_TAIL");

    void use(size_t k) {
        work_ += k;
        if (work_ > max_work_) throw SizeLimit("the module standard basis did not finish within its work budget");
        if ((work_ & ((size_t(1) << 22) - 1)) < k && max_resident_ && resident_bytes() > max_resident_)
            throw SizeLimit("the module standard basis passed the resident memory limit");
    }

    YPoly<F> shifted(Index head, Index factor) {
        YPoly<F> out;
        const YPoly<F>& h = rows_[head];
        out.reserve(h.size());
        use(h.size());
        for (const auto& t : h) {
            const Index m = mons_.product(Index(t.m / rp_), factor);
            if (m == missing) break;  // columns are sorted by degree
            out.push_back({Index(m * rp_ + t.m % rp_), t.c});
        }
        return out;
    }

    // r := r - r[0] * basis (basis monic with the same leading column), without the leading term
    void reduce_lead(YPoly<F>& r, const YPoly<F>& basis) {
        scratch_.clear();
        if (basis.size() == 1) {
            for (size_t i = 1; i < r.size(); ++i) scratch_.push_back(std::move(r[i]));
            r.swap(scratch_);
            return;
        }
        use(basis.size());
        const typename F::T lc = r.front().c;
        scratch_.reserve(r.size() + basis.size());
        size_t i = 1, j = 1;
        while (i < r.size() || j < basis.size()) {
            if (j == basis.size() || (i < r.size() && r[i].m < basis[j].m)) { scratch_.push_back(std::move(r[i++])); continue; }
            if (i < r.size() && r[i].m == basis[j].m) {
                F::submul(r[i].c, lc, basis[j].c);
                if (!F::zero(r[i].c)) scratch_.push_back(std::move(r[i]));
                ++i;
            } else {
                YT<F> t{basis[j].m, {}};
                F::mul(t.c, lc, basis[j].c);
                F::neg(t.c, t.c);
                scratch_.push_back(std::move(t));
            }
            ++j;
        }
        r.swap(scratch_);
    }

    // Remove r[at] with the monic basis row whose head is that column; the
    // terms before at are dropped (the caller has kept them).
    void reduce_at(YPoly<F>& r, size_t at, const YPoly<F>& basis) {
        scratch_.clear();
        use(basis.size());
        const typename F::T lc = r[at].c;
        scratch_.reserve(r.size() - at + basis.size());
        size_t i = at + 1, j = 1;
        while (i < r.size() || j < basis.size()) {
            if (j == basis.size() || (i < r.size() && r[i].m < basis[j].m)) { scratch_.push_back(std::move(r[i++])); continue; }
            if (i < r.size() && r[i].m == basis[j].m) {
                F::submul(r[i].c, lc, basis[j].c);
                if (!F::zero(r[i].c)) scratch_.push_back(std::move(r[i]));
                ++i;
            } else {
                YT<F> t{basis[j].m, {}};
                F::mul(t.c, lc, basis[j].c);
                F::neg(t.c, t.c);
                scratch_.push_back(std::move(t));
            }
            ++j;
        }
        r.swap(scratch_);
    }

    const YPoly<F>& row(Index c) {
        if (rows_[c].empty() && mult_[c].head != missing) rows_[c] = shifted(mult_[c].head, mult_[c].factor);
        return rows_[c];
    }

    void add_head(Index h) {
        const Index hm = Index(h / rp_);
        const size_t pos = h % rp_;
        const unsigned dh = mons_.degree(hm);
        // the cone of the new head
        for (Index m = 1; m < mons_.size() && dh + mons_.degree(m) < K_; ++m) {
            const Index col = Index(mons_.product(hm, m) * rp_ + pos);
            use(1);
            if (owned_[col]) continue;
            owned_[col] = 1;
            ++owned_count_;
            mult_[col] = {h, m};
        }
        // S-pairs with the earlier heads in the same position
        const unsigned n = mons_.width();
        const uint16_t* eh = mons_.exponents(hm);
        unsigned lcm[64];
        for (Index o : heads_) {
            if (o % rp_ != pos) continue;
            const uint16_t* eo = mons_.exponents(Index(o / rp_));
            unsigned d = 0;
            for (unsigned i = 0; i < n; ++i) { lcm[i] = std::max<unsigned>(eh[i], eo[i]); d += lcm[i]; }
            if (d >= K_) continue;
            pairs_[d].push_back({o, h});
            ++pending_;
        }
        heads_.push_back(h);
    }

    // Top reduction; a nonzero rest enters with a new head.
    bool insert_one(YPoly<F> r) {
        while (!r.empty()) {
            const Index p = r.front().m;
            if (!owned_[p]) {
                // Tail reduction: the stored row keeps only non-pivot
                // columns after its head (much shorter rows later on).
                if (tail_reduce_) {
                    YPoly<F> kept, rest;
                    kept.push_back(std::move(r.front()));
                    rest.assign(std::make_move_iterator(r.begin() + 1), std::make_move_iterator(r.end()));
                    for (size_t i = 0; i < rest.size();) {
                        if (!owned_[rest[i].m]) { kept.push_back(std::move(rest[i])); ++i; continue; }
                        reduce_at(rest, i, row(rest[i].m));
                        i = 0;
                    }
                    r.swap(kept);
                }
                typename F::T inv;
                F::inv(inv, r.front().c);
                for (auto& t : r) F::mul(t.c, t.c, inv);
                use(r.size());
                rows_[p] = std::move(r);
                owned_[p] = 1;
                ++owned_count_;
                add_head(p);
                return true;
            }
            reduce_lead(r, row(p));
        }
        return false;
    }

    void process_pairs() {
        const unsigned n = mons_.width();
        unsigned ea[64], eb[64];
        while (pending_ > 0) {
            size_t d = 0;
            while (pairs_[d].empty()) ++d;
            const auto pr = pairs_[d].back();
            pairs_[d].pop_back();
            --pending_;
            const uint16_t* xa = mons_.exponents(Index(pr.first / rp_));
            const uint16_t* xb = mons_.exponents(Index(pr.second / rp_));
            for (unsigned i = 0; i < n; ++i) {
                const unsigned l = std::max<unsigned>(xa[i], xb[i]);
                ea[i] = l - xa[i];
                eb[i] = l - xb[i];
            }
            const Index la = mons_.rank(ea), lb = mons_.rank(eb);
            if (la == missing || lb == missing) continue;
            YPoly<F> s = shifted(pr.first, la);
            if (s.empty()) continue;
            const YPoly<F> t = shifted(pr.second, lb);
            reduce_lead(s, t);
            ++pairs_done;
            if (!insert_one(std::move(s))) ++pairs_zero;
        }
    }

public:
    SBModule(const MonomialIndex& mons, size_t rp, unsigned K, size_t max_work, size_t max_resident)
        : mons_(mons), rp_(rp), K_(K), rows_(mons.size() * rp), mult_(mons.size() * rp),
          owned_(mons.size() * rp, 0), pairs_(K + 1), max_work_(max_work), max_resident_(max_resident) {}

    // Insert a row (sorted by column) and complete the standard basis.
    // Returns the row as it entered (v minus an element of W), empty if v lies in W.
    YPoly<F> insert(YPoly<F> r) {
        if (!insert_one(std::move(r))) return {};
        const YPoly<F> entered = rows_[heads_.back()];
        process_pairs();
        return entered;
    }
    void insert_quiet(YPoly<F> r) { insert_one(std::move(r)); }
    void complete() { process_pairs(); }

    size_t width() const { return rows_.size(); }
    size_t owned() const { return owned_count_; }
    bool is_pivot(size_t c) const { return owned_[c] != 0; }
    size_t heads() const { return heads_.size(); }
    size_t pairs_done = 0, pairs_zero = 0;
    size_t work() const { return work_; }
};

template <class F>
CertResult certificate_sb(const std::vector<YPoly<F>>& tangent, const std::vector<YMat<F>>& BF, size_t r, size_t p,
                          size_t idx1, unsigned K, const MonomialIndex& mons, YAcc<F>& acc, size_t max_resident,
                          unsigned& stable_from) {
    const size_t rp = r * p;
    const size_t nm = mons.size();
    const size_t N = nm * rp;
    acc.ensure(N);
    CertResult res;
    auto t0 = Clock::now();
    SBModule<F> W(mons, rp, K, size_t(4) << 30, max_resident);
    // 1. tf + m^K F
    {
        std::vector<const YPoly<F>*> gens;
        for (const auto& v : tangent) if (!v.empty()) gens.push_back(&v);
        std::stable_sort(gens.begin(), gens.end(), [](const YPoly<F>* a, const YPoly<F>* b) { return a->size() < b->size(); });
        for (const YPoly<F>* v : gens) W.insert_quiet(*v);
        W.complete();
    }
    res.quotient = N - W.owned();
    res.ms_span = ms_since(t0);
    t0 = Clock::now();
    // 2. the e_l and the closure under the BF_i
    typename F::T one;
    F::set_si(one, 1);
    std::vector<YPoly<F>> nw;
    for (size_t l = 0; l < p; ++l) {
        YPoly<F> e;
        e.push_back({Index(l * r + idx1), one});
        YPoly<F> v = W.insert(std::move(e));
        if (!v.empty()) nw.push_back(std::move(v));
    }
    while (!BF.empty() && !nw.empty()) {
        ++res.rounds;
        std::vector<YPoly<F>> fresh;
        for (const auto& Fi : BF)
            for (const YPoly<F>& v : nw) {
                for (const auto& t : v) {
                    const Index mon = Index(t.m / rp);
                    const unsigned dm = mons.degree(mon);
                    const size_t comp = t.m % rp, l = comp / r, j = comp % r;
                    for (size_t k = 0; k < r; ++k)
                        for (const auto& s : Fi[k * r + j]) {
                            if (dm + mons.degree(s.m) >= K) break;
                            acc.addmul(Index(mons.product(mon, s.m) * rp + l * r + k), s.c, t.c);
                        }
                }
                YPoly<F> row = acc.take();
                if (row.empty()) continue;
                YPoly<F> g = W.insert(std::move(row));
                if (!g.empty()) fresh.push_back(std::move(g));
            }
        nw.swap(fresh);
        res.new_vectors += nw.size();
    }
    res.ms_closure = ms_since(t0);
    if (std::getenv("ATLAS_TM_ALG_DEBUG"))
        fprintf(stderr, "K=%u N=%zu owned=%zu heads=%zu pairs=%zu zero=%zu work=%zu span=%.1f closure=%.1f\n", K, N,
                W.owned(), W.heads(), W.pairs_done, W.pairs_zero, W.work(), res.ms_span, res.ms_closure);
    res.rank = W.owned();
    res.c = N - W.owned();
    // c_(K-1) = c_K iff every column of degree K-1 is a pivot of W; the
    // smallest d with every column of degree d..K-1 a pivot.
    stable_from = K;
    for (unsigned d = K; d-- > 0;) {
        bool all = true;
        for (size_t col = mons.below(d) * rp; col < mons.below(d + 1) * rp && all; ++col)
            if (!W.is_pivot(col)) all = false;
        if (!all) break;
        stable_from = d;
    }
    res.ok = stable_from <= K - 1;
    return res;
}

// ------------------------------------------------------------- the core

struct RunOut {
    long code = -2;
    unsigned K = 0;
    unsigned stable_from = 0;  // new certificate: every column of degree stable_from..K-1 is a pivot
    Json::Value screen;        // the screened certificate over QQ, if tried
    std::string reason;
    std::string choice;
    size_t r = 0;
    double ms_setup = 0, ms_improve = 0, ms_tangent = 0, ms_cert = 0;
    Json::Value steps{Json::arrayValue};
};

template <class F>
typename F::T determinant(std::vector<typename F::T> A, size_t p) {
    typename F::T det;
    F::set_si(det, 1);
    for (size_t col = 0; col < p; ++col) {
        size_t piv = col;
        while (piv < p && F::zero(A[piv * p + col])) ++piv;
        if (piv == p) { F::clear(det); return det; }
        if (piv != col) {
            for (size_t b = 0; b < p; ++b) std::swap(A[piv * p + b], A[col * p + b]);
            F::neg(det, det);
        }
        F::mul(det, det, A[col * p + col]);
        typename F::T inv;
        F::inv(inv, A[col * p + col]);
        for (size_t a = col + 1; a < p; ++a) {
            if (F::zero(A[a * p + col])) continue;
            typename F::T k;
            F::mul(k, A[a * p + col], inv);
            for (size_t b = col; b < p; ++b) F::submul(A[a * p + b], k, A[col * p + b]);
        }
    }
    return det;
}

// The reduction modulo the prime of exact vectors; throws UnluckyReduction
// if a denominator vanishes.
struct UnluckyReduction {};
YPoly<FieldP> reduce_mod_p(const YPoly<FieldQ>& v) {
    YPoly<FieldP> out;
    out.reserve(v.size());
    for (const auto& t : v) {
        const uint64_t den = fmpz_fdiv_ui(fmpq_denref(t.c.v), PRIME);
        if (den == 0) throw UnluckyReduction{};
        const uint64_t num = fmpz_fdiv_ui(fmpq_numref(t.c.v), PRIME);
        const uint64_t val = num * n_invmod(den, PRIME) % PRIME;
        if (val) out.push_back({t.m, val});
    }
    return out;
}

struct ScreenOut {
    bool ok = false;
    size_t cp = 0;
    long cq = -1;
    unsigned level = 0;
    double ms_modular = 0, ms_exact = 0;
    std::string note;
};

// The screened certificate at level K (data over QQ correct modulo m^K).
// Notation: W_Q = the closure over QQ, W_p = the closure of the reduced
// generators under the reduced BF_i over GF(p), c_k = dim F/(W + m^k F).
//  (a) c_k(Q) <= c_k(p) for every k: L = W_Q cap Z_(p)^N is a saturated
//      lattice of rank dim W_Q, stable under the shifts and the p-integral
//      BF_i and containing the p-integral generators, so its reduction
//      (of dimension dim W_Q) contains W_p.
//  (b) The module standard basis modulo p (every recorded pivot is a
//      leading column of W_p) shows that every column of degree d..K-1 is a
//      pivot, so c_K(p) <= cp, the number of non-pivot columns (all of
//      degree < d).
//  (c) The staged exact elimination at level d gives c_d(Q) exactly.
// If c_d(Q) = cp then c_d(Q) <= c_(K-1)(Q) <= c_K(Q) <= c_K(p) <= cp = c_d(Q):
// all equal, so m^(K-1) F lies in W_Q + m^K F, Nakayama over R makes it
// final, and the codimension is c_K(Q) = cp. Otherwise (unlucky prime): no
// conclusion, the caller runs the full exact certificate.
template <class F, class Build>
ScreenOut screened(const std::vector<YPoly<FieldQ>>& tangent, const std::vector<YMat<FieldQ>>& BF,
                   const AlgData<FieldQ>& D, size_t p, unsigned K, size_t n, const TmAlgOptions& options,
                   Build& build, YAcc<FieldQ>& acc) {
    ScreenOut so;
    auto t0 = Clock::now();
    const size_t r = D.r;
    std::vector<YPoly<FieldP>> tp;
    std::vector<YMat<FieldP>> BFp;
    try {
        for (const auto& v : tangent) tp.push_back(reduce_mod_p(v));
        for (const auto& M : BF) {
            YMat<FieldP> Mp;
            for (const auto& e : M) Mp.push_back(reduce_mod_p(e));
            BFp.push_back(std::move(Mp));
        }
    } catch (const UnluckyReduction&) {
        so.note = "a denominator of the data vanishes modulo the prime";
        return so;
    }
    MonomialIndex mons(unsigned(n), K, options.max_columns);
    YAcc<FieldP> accp;
    accp.ensure(std::max(mons.size() * r * p, mons.size()));
    unsigned d = K;
    const CertResult crp = certificate_sb<FieldP>(tp, BFp, r, p, D.idx1, K, mons, accp, options.max_resident_bytes, d);
    so.ms_modular = ms_since(t0);
    so.cp = crp.c;
    if (!crp.ok) {
        so.note = "not stable modulo the prime at this K";
        return so;
    }
    d = std::max(d, 1u);
    so.level = d;
    t0 = Clock::now();
    MonomialIndex mons_d(unsigned(n), d, options.max_columns);
    acc.ensure(std::max(mons_d.size() * r * p, mons_d.size()));
    std::vector<YPoly<FieldQ>> td;
    std::vector<YMat<FieldQ>> BFd;
    build(mons_d, d, td, BFd);
    const char* exact_env = std::getenv("ATLAS_TM_ALG_EXACT");
    unsigned dq = d;
    const CertResult crq = exact_env && std::string(exact_env) == "sb"
                               ? certificate_sb<FieldQ>(td, BFd, r, p, D.idx1, d, mons_d, acc,
                                                        options.max_resident_bytes, dq)
                               : certificate<FieldQ>(td, BFd, r, p, D.idx1, d, mons_d, acc);
    so.ms_exact = ms_since(t0);
    so.cq = long(crq.c);
    so.ok = crq.c == crp.c;
    so.note = so.ok ? "exact count at level d equals the modular count" : "unlucky prime: counts differ";
    return so;
}

// The next increasing n-subset of 0..p-1 (AaNextComb), false after the last.
bool next_subset(std::vector<size_t>& c, size_t p) {
    const size_t n = c.size();
    size_t i = n;
    while (i > 0 && c[i - 1] == p - n + i - 1) --i;
    if (i == 0) return false;
    ++c[i - 1];
    for (size_t j = i; j < n; ++j) c[j] = c[j - 1] + 1;
    return true;
}

template <class F>
RunOut run_alg(const std::vector<XPoly<F>>& f, size_t n, size_t p, unsigned start, const TmAlgOptions& options,
              bool use_new, bool screen = false) {
    RunOut out;
    WorkCounter work;
    try {
        // 1. The n finite components.
        std::vector<XPoly<F>> gf = f;
        auto first_n = [&](const std::vector<XPoly<F>>& h) { return std::vector<XPoly<F>>(h.begin(), h.begin() + long(n)); };
        out.choice = "first n components";
        if (local_vdim(first_n(f), n, work) < 0) {
            std::vector<size_t> cb(n), best;
            for (size_t i = 0; i < n; ++i) cb[i] = i;
            long bm = -1;
            do {
                std::vector<XPoly<F>> fs;
                for (size_t i : cb) fs.push_back(f[i]);
                const long mu = local_vdim(fs, n, work);
                if (mu >= 0 && (bm < 0 || mu < bm)) { bm = mu; best = cb; }
            } while (next_subset(cb, p));
            if (bm >= 0) {
                std::vector<size_t> perm = best;
                std::vector<char> used(p, 0);
                for (size_t i : best) used[i] = 1;
                for (size_t i = 0; i < p; ++i) if (!used[i]) perm.push_back(i);
                out.choice = "components";
                for (size_t i = 0; i < p; ++i) { gf[i] = f[perm[i]]; out.choice += " " + std::to_string(perm[i] + 1); }
            } else {
                long seed = 12345;
                bool found = false;
                for (int tries = 0; tries < 20 && !found; ++tries) {
                    std::vector<long> A(p * p);
                    std::vector<typename F::T> AF(p * p);
                    for (size_t k = 0; k < p * p; ++k) {
                        seed = (seed * 1103 + 12345) % 32749;
                        A[k] = seed % 19 - 9;
                        F::set_si(AF[k], A[k]);
                    }
                    if (F::zero(determinant<F>(AF, p))) continue;
                    std::vector<XPoly<F>> fs(p);
                    for (size_t i = 0; i < p; ++i) {
                        for (size_t j = 0; j < p; ++j)
                            for (const auto& t : f[j]) {
                                XT<F> s{t.e, t.deg, {}};
                                F::mul(s.c, AF[i * p + j], t.c);
                                fs[i].push_back(std::move(s));
                            }
                        xnormalize(fs[i]);
                    }
                    if (local_vdim(first_n(fs), n, work) >= 0) {
                        found = true;
                        gf = fs;
                        out.choice = "linear change";
                        for (long a : A) out.choice += " " + std::to_string(a);
                    }
                }
                if (!found) {
                    out.reason = "no linear change of the target made f_1..f_n finite (20 tries)";
                    return out;
                }
            }
        }
        const std::vector<XPoly<F>> fhat = first_n(gf);

        // 2. The data.
        auto t0 = Clock::now();
        AlgData<F> D = alg_data(fhat, n, work);
        out.ms_setup = ms_since(t0);
        out.r = D.r;
        const size_t r = D.r, rp = r * p;
        // the polynomials represented: (df_l/dx_i) g_j and f_i g_j (i > n)
        std::vector<std::vector<XPoly<F>>> dgf(p, std::vector<XPoly<F>>(n));
        for (size_t l = 0; l < p; ++l)
            for (size_t i = 0; i < n; ++i) dgf[l][i] = xderiv(gf[l], i);

        YAcc<F> acc, acc_vec;
        // The vectors of tf at level k (data correct modulo m^k) and the
        // matrices BF_i.
        auto build = [&](const MonomialIndex& mons, unsigned k, std::vector<YPoly<F>>& tangent,
                         std::vector<YMat<F>>& BF) {
            Representation<F> rep(D, mons, k, acc);
            acc_vec.ensure(mons.size() * rp);
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < r; ++j) {
                    for (size_t l = 0; l < p; ++l) {
                        if (dgf[l][i].empty()) continue;
                        YVec<F> v = rep.of_poly(xmul_mono(dgf[l][i], D.g[j]));
                        for (size_t k = 0; k < r; ++k)
                            for (const auto& s : v[k]) acc_vec.add(Index(s.m * rp + l * r + k), s.c);
                    }
                    tangent.push_back(acc_vec.take());
                }
            for (size_t i = n; i < p; ++i) {
                YMat<F> Fi(r * r);
                for (size_t j = 0; j < r; ++j) {
                    YVec<F> v = rep.of_poly(xmul_mono(gf[i], D.g[j]));
                    for (size_t k = 0; k < r; ++k) Fi[k * r + j] = std::move(v[k]);
                }
                BF.push_back(std::move(Fi));
            }
        };
        unsigned K = start > 0 ? start : 2, Kold = 0;
        while (K <= options.budget) {
            MonomialIndex mons(unsigned(n), K, options.max_columns);
            if (mons.size() * rp > options.max_columns)
                throw SizeLimit("F/m^" + std::to_string(K) + " F has more than " + std::to_string(options.max_columns)
                                + " columns");
            acc.ensure(std::max(mons.size() * rp, mons.size()));
            // 3. improvement to degree K
            t0 = Clock::now();
            while (D.degM < K) sweep(D, mons, acc);
            const double ms_imp = ms_since(t0);
            out.ms_improve += ms_imp;
            // 4. tangent module at degree K
            t0 = Clock::now();
            std::vector<YPoly<F>> tangent;
            std::vector<YMat<F>> BF;
            build(mons, K, tangent, BF);
            const double ms_tan = ms_since(t0);
            out.ms_tangent += ms_tan;
            if constexpr (std::is_same_v<F, FieldQ>) {
                if (screen && K == start) {
                    t0 = Clock::now();
                    const ScreenOut so = screened<F>(tangent, BF, D, p, K, n, options, build, acc);
                    out.ms_cert += ms_since(t0);
                    Json::Value sc(Json::objectValue);
                    sc["K"] = K;
                    sc["ok"] = so.ok;
                    sc["modular_c"] = Json::UInt64(so.cp);
                    sc["exact_level"] = so.level;
                    sc["exact_c"] = Json::Int64(so.cq);
                    sc["ms_modular"] = so.ms_modular;
                    sc["ms_exact"] = so.ms_exact;
                    sc["note"] = so.note;
                    out.screen = sc;
                    if (so.ok) {
                        Json::Value step(Json::objectValue);
                        step["K"] = K;
                        step["c"] = Json::UInt64(so.cp);
                        step["ok"] = true;
                        step["screened"] = true;
                        step["exact_level"] = so.level;
                        step["ms_improve"] = ms_imp;
                        step["ms_tangent"] = ms_tan;
                        step["ms_certificate"] = so.ms_modular + so.ms_exact;
                        out.steps.append(step);
                        out.code = long(so.cp);
                        out.K = K;
                        return out;
                    }
                }
            }
            // 5. certificate
            Json::Value step(Json::objectValue);
            step["K"] = K;
            t0 = Clock::now();
            unsigned stable_from = K;
            const CertResult cr = use_new ? certificate_sb(tangent, BF, r, p, D.idx1, K, mons, acc,
                                                           options.max_resident_bytes, stable_from)
                                          : certificate(tangent, BF, r, p, D.idx1, K, mons, acc);
            if (use_new) step["stable_from"] = stable_from;
            const double ms_cert = ms_since(t0);
            out.ms_cert += ms_cert;
            step["c"] = Json::UInt64(cr.c);
            step["ok"] = cr.ok;
            step["columns"] = Json::UInt64(mons.size() * rp);
            step["rank"] = Json::UInt64(cr.rank);
            step["closure_rounds"] = Json::UInt64(cr.rounds);
            step["new_vectors"] = Json::UInt64(cr.new_vectors);
            step["quotient"] = Json::UInt64(cr.quotient);
            step["ms_span"] = cr.ms_span;
            step["ms_closure"] = cr.ms_closure;
            step["ms_improve"] = ms_imp;
            step["ms_tangent"] = ms_tan;
            step["ms_certificate"] = ms_cert;
            out.steps.append(step);
            if (cr.ok) {
                out.code = long(cr.c);
                out.K = K;
                out.stable_from = stable_from;
                return out;
            }
            if (options.max_resident_bytes && resident_bytes() > options.max_resident_bytes) {
                out.reason = "More than " + std::to_string(options.max_resident_bytes >> 20)
                             + " MB resident and not certified at K = " + std::to_string(K);
                return out;
            }
            Kold = K;
            K = K + (K + 3) / 4;
            if (K > options.budget && Kold < options.budget) K = options.budget;
        }
        out.reason = "certificate not reached up to K = " + std::to_string(options.budget)
                     + " (target filtration); the codimension may be infinite";
    } catch (const SizeLimit& limit) {
        out.code = -2;
        out.reason = std::string("Size limit: ") + limit.what() + ".";
    } catch (const std::runtime_error& e) {
        out.code = -2;
        out.reason = std::string("AlgData refused the data: ") + e.what() + ".";
    }
    return out;
}

template <class F>
std::vector<XPoly<F>> convert(const Basis& f, size_t n) {
    std::vector<XPoly<F>> out;
    for (const auto& c : f) out.push_back(from_polynomial<F>(c, n));
    return out;
}

// dim_0 V(I), -1 when the origin is not on V(I).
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

Json::Value phases(const RunOut& run, double ms_modular) {
    Json::Value ph(Json::objectValue);
    ph["setup"] = run.ms_setup;
    ph["improve"] = run.ms_improve;
    ph["tangent"] = run.ms_tangent;
    ph["certificate"] = run.ms_cert;
    ph["modular"] = ms_modular;
    return ph;
}

}  // namespace

Json::Value ae_codimension_tm_alg(const Basis& f, const std::vector<std::string>& names, const TmAlgOptions& options) {
    if (f.empty() || names.empty())
        throw std::invalid_argument("Provide at least one source coordinate and one map component.");
    const Powers origin(names.size());
    for (const auto& component : f)
        if (component.count(origin)) throw std::invalid_argument("Each map component must vanish at the origin.");
    const auto started = Clock::now();
    const size_t n = names.size(), p = f.size();
    // ATLAS_TM_ALG_IMPL=old: the first port (staged exact elimination at the
    // modular K); otherwise the module standard basis certificate with the
    // screened data degree.
    const char* impl_env = std::getenv("ATLAS_TM_ALG_IMPL");
    const bool use_new = !(impl_env && std::string(impl_env) == "old");

    Json::Value result(Json::objectValue);
    result["method"] = "tm_alg";
    result["budget"] = options.budget;
    result["impl"] = use_new ? "new" : "old";
    auto finish = [&](long code, const std::string& reason) {
        result["tm_code"] = Json::Int64(code);
        if (code >= 0) {
            result["finite"] = true;
            result["value"] = std::to_string(code);
            result["status"] = "finite";
        } else {
            // AeAlg cannot prove infinity: -2 is "no answer".
            result["finite"] = Json::Value();
            result["value"] = Json::Value();
            result["status"] = "no_answer";
            result["reason"] = reason;
        }
        result["elapsed_ms"] = ms_since(started);
        return result;
    };
    if (n > p) return finish(-2, "n > p (the source has more variables than f has components).");
    if (local_dimension(f, names) > 0) return finish(-2, "f is not finite (O_X/(f) has infinite dimension).");

    // Modular guidance: denominators divisible by the prime turn it off; a
    // numerator divisible by it makes a -2 modulo the prime inconclusive.
    bool okp = true, chg = false;
    for (const auto& component : f)
        for (const auto& [powers, coeff] : component) {
            (void)powers;
            if (mpz_fdiv_ui(coeff.get_den_mpz_t(), PRIME) == 0) okp = false;
            if (mpz_fdiv_ui(coeff.get_num_mpz_t(), PRIME) == 0) chg = true;
        }
    unsigned start = 0;
    double ms_modular = 0;
    std::string guidance;
    if (options.modular && !okp) guidance = "no modular guidance (a denominator is divisible by 536870879)";
    if (options.modular && okp) {
        const auto t0 = Clock::now();
        const RunOut mp = run_alg<FieldP>(convert<FieldP>(f, n), n, p, 0, options, use_new);
        ms_modular = ms_since(t0);
        Json::Value mod(Json::objectValue);
        mod["prime"] = Json::UInt64(PRIME);
        mod["impl"] = use_new ? "new" : "old";
        mod["tm_code"] = Json::Int64(mp.code);
        mod["K"] = mp.K;
        if (use_new && mp.code >= 0) mod["stable_from"] = mp.stable_from;
        mod["ms"] = ms_modular;
        mod["phases_ms"] = phases(mp, 0);
        mod["steps"] = mp.steps;
        if (!mp.reason.empty()) mod["reason"] = mp.reason;
        result["modular"] = mod;
        if (mp.code == -2 && !chg) {
            result["phases_ms"] = phases(RunOut(), ms_modular);
            result["fhat"] = mp.choice;
            result["multiplicity"] = Json::UInt64(mp.r);
            return finish(-2, "certificate not reached modulo 536870879 up to K = " + std::to_string(options.budget)
                                  + "; the codimension may be infinite (" + mp.reason + ")");
        }
        if (mp.code == -2) {
            guidance = "modular guidance: -2 modulo 536870879, run over QQ without guidance";
        } else {
            start = mp.K;
            guidance = "modular guidance: " + std::to_string(mp.code) + " at K = " + std::to_string(mp.K)
                       + " modulo 536870879";
            if (use_new) guidance += "; screened exact certificate";
        }
    }
    // The exact certificate: the staged elimination (fraction-free) or the
    // module standard basis over QQ (ATLAS_TM_ALG_EXACT=sb).
    const char* exact_env = std::getenv("ATLAS_TM_ALG_EXACT");
    const bool exact_sb = use_new && exact_env && std::string(exact_env) == "sb";
    const RunOut q = run_alg<FieldQ>(convert<FieldQ>(f, n), n, p, start, options, exact_sb, use_new && start > 0);
    if (!q.screen.isNull()) result["modular"]["screen"] = q.screen;
    result["phases_ms"] = phases(q, ms_modular);
    result["steps"] = q.steps;
    result["fhat"] = q.choice;
    result["multiplicity"] = Json::UInt64(q.r);
    result["guidance"] = guidance;
    if (q.code >= 0) {
        result["data_degree"] = q.K;
        result["info"] = "target filtration, certified at K = " + std::to_string(q.K) + "; " + q.choice
                         + (guidance.empty() ? "" : "; " + guidance);
    }
    return finish(q.code, q.reason);
}

}  // namespace atlas::local
