// The ThomMather method Filt for the A_e-codimension of a map germ.
//
// This is a port of AeCodimFixedXFilt of ThomMather.lib (Section 6: AeFiltCore,
// AeFiltLevelDim, AeFiltSigmaTest and the driver AeNormalFixedXFiltRaw), for a
// regular source: no source ideal X, no unfolding parameters, coefficients in QQ.
// It is independent of ae_codimension() and shares none of its decisions.
//
// Notation: f = (f_1..f_p) : (QQ^n,0) -> (QQ^p,0), O = QQ[[x]], m its maximal
// ideal, theta = theta(f) = O^p, T_n = tf(theta_n) = O<d f/d x_i>,
// TK_e f = T_n + f^*(m_p) theta, TA_e f = T_n + span{f^a e_j}.
//
// Pass at level D (AeFiltCore):
//   V_D = theta/(T_n + m^D theta), with the basis B of standard monomial
//   vectors x^b e_j of degree < D, sorted by degree. Singular takes B from a
//   standard basis of jet(T_n, D-1) in (ds, C); here the rows x^a dF/dx_i
//   modulo m^D are put in echelon form with the pivot at the lowest column
//   (columns sorted by degree, a local degree ordering) and B is the set of
//   non-pivot columns. Both give a basis of V_D made of monomial vectors, and
//   the number of elements of B in each degree is the same for every local
//   degree ordering.
//   The products f^a modulo m^D for all exponents a (including a = 0), level
//   by level with non-decreasing indices, exactly as in AeFiltCore; then the
//   vectors f^a e_j, their normal forms modulo T_n + m^D theta (Singular:
//   reduce_bound; here the remainder modulo the reduced echelon form), and an
//   echelon form of those normal forms with the pivot at the lowest position
//   of B (Singular: interred on homogenized vectors, or std of the coefficient
//   matrix). c(D) = number of non-pivot positions = dim theta/(TA_e f + m^D
//   theta), top(D) = largest degree of a non-pivot position (-1 if none).
//   That last echelon form is fraction free (ZEchelon: primitive integer
//   rows, as Singular keeps polynomials), shortest rows first; with monic
//   rational rows the coefficients grew so much that it was 17 to 50 times
//   slower. Its pivot set depends only on the span, not on the order.
//
// Certificate (Mond-Nuno, Lemma 6.3): l = least integer with m^l theta in
// TK_e f. If top(D) < D - l then m^(D-l) theta lies in TA_e f + m^D theta, so
// m^k theta lies in TA_e f + f^*(m_p) m^k theta for k = D - l, and Nakayama
// over O_p gives m^k theta in TA_e f: c(D) is the A_e-codimension.
//
// Before the passes (AeNormalFixedXFiltRaw, AeFiltLevelDim):
//   1. finite singularity type: C = the p x p minors of df if p <= n, else 0.
//      If V(f + C) is positive dimensional at 0: not A-finite (code -1).
//   2. s = least integer with m^s in f + C (1 + top degree of the standard
//      monomials of f + C), found from echelon forms of (f + C) mod m^d.
//   3. l and k = dim theta/TK_e f from the echelon form of TK_e f mod m^s
//      (m^s theta lies in TK_e f because (f + C) theta does).
//   4. Sigma test (AeFiltSigmaTest): if the critical set V(minors of size
//      min(n,p) of df) has dimension at 0 above max(0, n - |n-p| - 1), f is not
//      stable off 0, hence not A-finite (code -1). Singular decides the local
//      dimension by two cheap global tests and then Mora's std; here Atlas's
//      dimension_at_point decides it directly.
//   5. If n <= p and f is not finite (dim_0 V(f) > 0): no answer (code -2),
//      the certificate does not apply.
//   6. Passes from D = l + 2. If a pass is not certified, the next level is
//      D' = top + 1 + l once ("just enough"), otherwise max(D + l, D + 1 + D/4).
//
// Not ported: the cheap finiteness tests AeNFCheap (a separate method in
// ThomMather.lib, called once after the passes stop being tiny), the
// positive-characteristic branch, and the budgets that Singular only uses for
// vmax < 30000 (parallel races).

#include "ae_tm_filt.hpp"
#include "ae_tm_filt_kernel.hpp"
#include "ae_tm_jets.hpp"
#include "local_dimension.hpp"
#include "local_monomial.hpp"
#include "primary_decomposition.hpp"

#include <chrono>
#include <cstdlib>
#include <functional>
#include <optional>
#include <set>
#include <type_traits>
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

// A vector of theta(f) as terms (exponent, component, coefficient), before
// it is placed in the jet space of one level.
struct VTerm {
    Powers powers;
    unsigned component;
    mpq_class coeff;
};
using Vector = std::vector<VTerm>;

Row jet_row(const Vector& v, const MonomialIndex& mons, unsigned p) {
    Row row;
    for (const auto& t : v) {
        const Index m = mons.id(t.powers);
        if (m == missing || t.coeff == 0) continue;
        row.push_back({m * p + t.component, Q(t.coeff)});
    }
    std::sort(row.begin(), row.end(), [](const Term& a, const Term& b) { return a.col < b.col; });
    return row;
}

Row poly_row(const Polynomial& f, const MonomialIndex& mons) {
    Vector v;
    for (const auto& [e, c] : f) v.push_back({e, 0, c});
    return jet_row(v, mons, 1);
}

// Insert x^a g for every generator g and monomial a, modulo m^cutoff: the jet
// of the O-module generated by the rows.
void close_span(Echelon& space, const std::vector<Row>& generators, const MonomialIndex& mons, unsigned p) {
    for (Index a = 0; a < mons.size(); ++a) {
        for (const Row& g : generators) {
            if (g.empty() || mons.degree(a) + mons.degree(g.front().col / p) >= mons.cutoff()) continue;
            Row r;
            r.reserve(g.size());
            for (const auto& t : g) {
                // Columns are sorted by degree: once out of range, all later terms are.
                const Index m = mons.product(t.col / p, a);
                if (m == missing) break;
                r.push_back({m * p + t.col % p, t.value});
            }
            space.insert(std::move(r));
        }
    }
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

// Determinant of the submatrix of M on these rows and columns (Laplace along rows).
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
        while (i > 0 && s[i-1] == total - size + i - 1) --i;
        if (i == 0) return;
        ++s[i-1];
        for (size_t k = i; k < size; ++k) s[k] = s[k-1] + 1;
    }
}

// All m x m minors of the p x n matrix M (Singular: minor(M, m)).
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

struct Germ {
    size_t n, p;
    Basis f;
    std::vector<std::vector<Polynomial>> jac;  // jac[j][i] = d f_j / d x_i
    std::vector<Vector> tangent;               // tf(d/dx_i), i = 1..n
};

// s = least integer with m^s in the ideal (assumed of finite colength).
unsigned power_in_ideal(const Basis& ideal, size_t n, const TmFiltOptions& options) {
    for (unsigned d = 2;; d *= 2) {
        MonomialIndex mons(n, d, options.max_columns);
        Echelon space(mons.size());
        std::vector<Row> gens;
        for (const auto& g : ideal) gens.push_back(poly_row(g, mons));
        close_span(space, gens, mons, 1);
        const unsigned k = space.first_full_degree([&](Index c) { return mons.degree(c); });
        // Every monomial of degree k..d-1 is in I + m^d: m^k in I + m^(k+1), Nakayama.
        if (k < d) return k;
    }
}

struct Level {
    unsigned l;  // least l with m^l theta in TK_e f
    size_t k;    // dim theta / TK_e f
};

Level tk_level(const Germ& g, unsigned s, const TmFiltOptions& options) {
    if (s == 0) return {0, 0};
    MonomialIndex mons(g.n, s, options.max_columns / g.p);
    Echelon space(mons.size() * g.p);
    std::vector<Row> gens;
    for (const auto& v : g.tangent) gens.push_back(jet_row(v, mons, g.p));
    for (size_t j = 0; j < g.p; ++j)
        for (size_t k = 0; k < g.p; ++k) {
            Vector v;
            for (const auto& [e, c] : g.f[j]) v.push_back({e, static_cast<unsigned>(k), c});
            gens.push_back(jet_row(v, mons, g.p));
        }
    close_span(space, gens, mons, g.p);
    Level level{0, 0};
    for (Index c = 0; c < space.width(); ++c)
        if (!space.is_pivot(c)) {
            ++level.k;
            level.l = std::max(level.l, mons.degree(c / g.p) + 1);
        }
    return level;
}

struct Pass {
    unsigned D = 0;
    long c = -2;          // codimension modulo m^D, -2 if a guard stopped the pass
    int top = -1;         // largest degree of a basis element of the quotient
    size_t v = 0;         // dim theta/(T_n + m^D theta)
    size_t w = 0;         // number of vectors f^a e_j
    size_t products = 0;  // number of products f^a (including 1)
    double ms_tangent = 0, ms_products = 0, ms_reduce = 0;
    std::string guard;
    std::string field;    // sparse implementation: "mod p" or "QQ"
    std::vector<std::pair<std::vector<unsigned long>, unsigned>> basis;  // (exponents, component) of the quotient basis
};

// One pass of AeFiltCore at level D.
Pass filt_core(const Germ& g, unsigned D, const TmFiltOptions& options) {
    Pass pass;
    pass.D = D;
    const unsigned p = g.p;
    auto start = Clock::now();
    MonomialIndex mons(g.n, D, options.max_columns / p);
    const size_t width = mons.size() * p;

    // V_D = theta/(T_n + m^D theta) and its monomial basis B (non-pivot columns).
    Echelon tangent(width);
    std::vector<Row> gens;
    for (const auto& v : g.tangent) gens.push_back(jet_row(v, mons, p));
    close_span(tangent, gens, mons, p);
    Accumulator acc(width);
    tangent.make_reduced(acc);
    std::vector<Index> position(width, missing);
    std::vector<unsigned> degree_of;
    for (Index c = 0; c < width; ++c)
        if (!tangent.is_pivot(c)) {
            position[c] = static_cast<Index>(degree_of.size());
            degree_of.push_back(mons.degree(c / p));
        }
    pass.v = degree_of.size();
    pass.ms_tangent = ms_since(start);
    if (pass.v > options.max_quotient) {
        pass.guard = "theta/(tf + m^" + std::to_string(D) + " theta) has dimension " + std::to_string(pass.v)
                     + " > " + std::to_string(options.max_quotient);
        return pass;
    }

    // The products f^a modulo m^D, level by level with non-decreasing indices:
    // level[i] holds the products of the current level whose last factor is f_i.
    start = Clock::now();
    Accumulator pacc(mons.size());
    std::vector<Row> f_rows;
    for (const auto& fj : g.f) f_rows.push_back(poly_row(fj, mons));
    std::vector<Row> G;
    {
        Row one;
        one.push_back({0, Q()});
        fmpq_one(one.back().value.v);
        G.push_back(std::move(one));
    }
    std::vector<std::vector<Row>> level(p);
    bool first = true;
    while (true) {
        std::vector<std::vector<Row>> next(p);
        bool any = false;
        for (size_t i = 0; i < p; ++i) {
            if (first) {
                if (!f_rows[i].empty()) { next[i].push_back(f_rows[i]); any = true; }
                continue;
            }
            for (size_t j = 0; j <= i; ++j)
                for (const Row& prev : level[j]) {
                    Row prod = multiply(f_rows[i], prev, mons, pacc);
                    if (!prod.empty()) { next[i].push_back(std::move(prod)); any = true; }
                }
        }
        first = false;
        if (!any) break;
        for (size_t i = 0; i < p; ++i)
            for (const Row& r : next[i]) G.push_back(r);
        level.swap(next);
    }
    pass.products = G.size();
    pass.w = G.size() * p;
    pass.ms_products = ms_since(start);
    if (pass.v == 0) {
        pass.c = 0;
        pass.top = -1;
        return pass;
    }

    // Normal forms of the f^a e_j modulo T_n + m^D theta, and their echelon
    // form with the pivot at the lowest position of B.
    start = Clock::now();
    std::vector<ZRow> normals;
    normals.reserve(pass.w);
    Accumulator vacc(width);
    for (const Row& prod : G) {
        for (unsigned j = 0; j < p; ++j) {
            Row vec;
            vec.reserve(prod.size());
            for (const auto& t : prod) vec.push_back({t.col * p + j, t.value});
            Row normal = tangent.remainder(vec, vacc);
            for (auto& t : normal) t.col = position[t.col];  // sorted: positions are increasing
            if (!normal.empty()) normals.push_back(integer_row(normal));
        }
    }
    // Shortest rows first (as Singular's interred orders its input); the
    // pivot columns of the span do not depend on the order.
    std::stable_sort(normals.begin(), normals.end(),
                     [](const ZRow& a, const ZRow& b) { return a.size() < b.size(); });
    ZEchelon span(pass.v);
    for (auto& row : normals) {
        if (span.rank() == pass.v) break;  // the quotient is already zero
        span.insert(std::move(row));
    }
    pass.c = static_cast<long>(pass.v - span.rank());
    pass.top = -1;
    std::vector<Index> column_of(pass.v);
    for (Index c = 0; c < width; ++c) if (position[c] != missing) column_of[position[c]] = c;
    for (Index c = 0; c < pass.v; ++c)
        if (!span.is_pivot(c)) {
            pass.top = std::max<int>(pass.top, degree_of[c]);
            const uint16_t* e = mons.exponents(column_of[c] / p);
            pass.basis.push_back({std::vector<unsigned long>(e, e + g.n), static_cast<unsigned>(column_of[c] % p)});
        }
    pass.ms_reduce = ms_since(start);
    return pass;
}


// ---------------------------------------------------------------------------
// The sparse implementation (default; ATLAS_TM_FILT_IMPL=old selects the one
// above). Same pass schedule and same certificate top(D) < D - l; the linear
// algebra follows Atlas's jets (native/jet_module.hpp, copied with larger
// limits into ae_tm_filt_kernel.hpp):
//  1. T_n + m^D theta as a truncated standard basis with lazy multiples.
//  2. The span of the f^a e_j modulo it from normal forms: only independent
//     products are extended by each f_j (breadth first). If f^b e_k lies in
//     N + span{Q_i} (N = T_n jet, Q_i the independent products), then
//     f_j f^b e_k lies in N + span{f_j Q_i}, since N is an O-module, and every
//     f_j Q_i is visited; by induction on |b| every f^a e_j is in the span.
//     The pivot set (lowest column, columns sorted by degree) depends only
//     on the span, and #pivots of degree >= k = dim(span cap m^k theta), so
//     c(D) and top(D) are the ones of the old implementation.
//  3. The passes run modulo a prime p > 2^61. When the modular pass at D
//     satisfies top_p < D - l, put d = top_p + 1 (every column of degree >= d
//     is a pivot mod p). With A the rows at level D, A' their truncation at
//     level d and E the columns of degree >= d (all in the modular span S):
//     rank_Q A >= rank_p A >= dim S = rank(S mod m^d) + dim E. If the exact
//     codimension at level d equals c_p(D), then rank(S mod m^d) =
//     rank_Q A', so rank_Q A = rank_Q A' + dim E: over Q too every column of
//     degree >= d is a pivot, top_Q(D) <= d - 1 < D - l (our certificate at
//     D) and c_Q(D) = c_Q(d) = c_p(D). Any S inside the modular row space
//     works (the Shift cache only adds genuine elements). If the counts
//     differ, the pass at D is redone over Q and the schedule continues over
//     Q. An unlucky prime can only delay the certificate.
//  4. The modular target span of the previous pass is reused (Atlas's Shift
//     cache) when D - D_old is a multiple of the order of some f_j.
namespace sparse {
namespace K = atlas::local::tm_filt_kernel;
using K::Index;
using K::Rational;
using K::Residue;

// The target span modulo the Jacobian jets. Modulo p: Atlas's semi-echelon
// with the Jacobian as base. Over QQ: fraction-free primitive integer rows
// (tm::ZEchelon), since monic rational rows grow (see the old pass above).
template <class F>
struct Span;
template <>
struct Span<Residue> {
    K::Echelon<Residue> e;
    Span(size_t width, K::Budget& budget, K::Echelon<Residue>* base) : e(width, budget, base) {}
    bool insert(const K::Row<Residue>& r) { return e.insert(r); }
    bool occupied(Index c) const { return e.occupied(c); }
    size_t rank() const { return e.pivots.size(); }
};
template <>
struct Span<Rational> {
    tm::ZEchelon e;
    const K::Echelon<Rational>* base;
    Span(size_t width, K::Budget&, const K::Echelon<Rational>* jacobian) : e(width), base(jacobian) {}
    bool insert(const K::Row<Rational>& r) {
        if (r.empty()) return false;
        tm::ZRow out;
        out.reserve(r.size());
        tm::Z den;
        fmpz_one(den.v);
        for (const auto& t : r) fmpz_lcm(den.v, den.v, fmpq_denref(t.value.v));
        for (const auto& t : r) {
            tm::ZTerm z{t.col, tm::Z()};
            fmpz_divexact(z.value.v, den.v, fmpq_denref(t.value.v));
            fmpz_mul(z.value.v, z.value.v, fmpq_numref(t.value.v));
            out.push_back(std::move(z));
        }
        return e.insert(std::move(out));
    }
    bool occupied(Index c) const { return base->occupied(c) || e.is_pivot(c); }
    size_t rank() const { return e.rank(); }
};

template <class F>
struct FiltJet {
    const Index p;
    K::Monomials mons;
    K::Budget& budget;
    K::Echelon<F> jacobian;
    std::vector<K::Row<F>> images;

    // Jets modulo m^D (monomials of degree <= D - 1), D >= 1.
    FiltJet(const Basis& f, Index n, Index D, K::Budget& work)
        : p(f.size()), mons(n, D - 1, p), budget(work), jacobian(mons.degree.size() * p, work), images(p) {
        const Index degree = D - 1;
        std::vector<K::Row<F>> derivatives(n);
        for (Index j = 0; j < p; ++j) {
            for (const auto& [powers, c] : f[j]) {
                const auto order = total_degree(powers);
                if (order > degree + 1) continue;
                if (order <= degree) push(images[j], mons.id(powers), c);
                Powers lowered = powers;
                for (Index i = 0; i < n; ++i) if (powers[i] > 0) {
                    --lowered[i];
                    push(derivatives[i], mons.id(lowered) * p + j, c * powers[i]);
                    ++lowered[i];
                }
            }
        }
        for (auto& row : images) K::sort_columns(row);
        for (auto& row : derivatives) K::sort_columns(row);
        jacobian.standard_basis(derivatives, mons, p);
    }

    static void push(K::Row<F>& row, Index col, const mpq_class& c) {
        K::Term<F> term{col, F()};
        K::assign(term.value, c);
        if (!K::is_zero(term.value)) row.push_back(std::move(term));
    }

    K::Row<F> multiply(const K::Row<F>& normal, Index j) {
        if (normal.empty()) return {};
        K::Row<F> terms;
        for (const auto& [a, coeff] : images[j]) {
            if (mons.degree[a] + mons.degree[normal.front().col / p] > mons.cutoff) break;
            for (const auto& [col, c] : normal) {
                if (mons.degree[a] + mons.degree[col / p] > mons.cutoff) break;
                budget.use(1);
                terms.push_back({mons.product(col / p, a) * p + col % p, F()});
                K::set_product(terms.back().value, c, coeff);
            }
        }
        return K::collect(std::move(terms));
    }

    struct Shift {
        Index degree = 0;
        std::vector<K::Row<F>> rows;
    };

    size_t width() const { return p * mons.degree.size(); }
    double ms_normal = 0, ms_span = 0;  // time in Jacobian normal forms and in the target span
    size_t v() const { return width() - jacobian.pivots.size(); }

    // c(D) and top(D) (Atlas's Jet::tangent with our outputs).
    std::pair<size_t, int> tangent(Shift* cache, std::vector<Index>* free = nullptr) {
        Span<F> tangent(width(), budget, &jacobian);
        Index axis = K::missing, exponent = 0;
        if (cache && cache->degree && cache->degree < mons.cutoff) {
            // Old columns keep their ids. If ord(g^r) = D - D_old then g^r
            // times an old representative (defined mod m^D_old) is exact mod
            // m^D; products with exponent of g >= r come from those rows.
            const Index gap = mons.cutoff - cache->degree;
            for (Index j = 0; j < p; ++j) if (!images[j].empty()) {
                const auto order = mons.degree[images[j].front().col];
                if (order && gap % order == 0 &&
                    (axis == K::missing || images[j].size() * (gap / order) < images[axis].size() * exponent)) {
                    axis = j;
                    exponent = gap / order;
                }
            }
            if (axis != K::missing) for (auto& row : cache->rows) {
                for (Index k = 0; k < exponent; ++k) row = multiply(row, axis);
                tangent.insert(jacobian.remainder(std::move(row)));
            }
        }
        std::vector<Index> stride(p), radix(p);
        Index box = p;
        for (Index j = 0; j < p; ++j) {
            stride[j] = box;
            if (images[j].empty()) { radix[j] = 1; continue; }
            radix[j] = 1 + mons.cutoff / mons.degree[images[j].front().col];
            if (j == axis) radix[j] = std::min(radix[j], exponent);
            if (box > 262144 / radix[j]) { box = 0; break; }
            box *= radix[j];
        }
        struct Product {
            K::Exponent b;
            Index key;
            K::Row<F> normal;
        };
        std::vector<Product> independent;
        std::vector<bool> visited(box);
        std::set<std::pair<K::Exponent, Index>> seen;
        const auto add = [&](K::Exponent b, Index key, K::Row<F> row) {
            auto t0 = Clock::now();
            K::Row<F> normal = jacobian.remainder(std::move(row));
            auto t1 = Clock::now();
            ms_normal += std::chrono::duration<double, std::milli>(t1 - t0).count();
            const bool independent_row = tangent.insert(normal);
            ms_span += ms_since(t1);
            if (independent_row) independent.push_back({std::move(b), key, std::move(normal)});
        };
        for (Index k = 0; k < p; ++k) {
            K::Row<F> unit(1);
            unit[0].col = k;
            K::set_one(unit[0].value);
            add(K::Exponent(box ? 0 : p), k, std::move(unit));
        }
        // Generation by generation: the extensions of the independent rows
        // of one generation are all formed before any is inserted, so over
        // QQ they can enter the fraction-free span shortest first (as the
        // old pass does). Any insertion order gives the same span: the
        // completeness argument above holds for every order.
        size_t begin = 0;
        while (begin < independent.size()) {
            const size_t end = independent.size();
            std::vector<Product> candidates;
            for (size_t i = begin; i < end; ++i) {
                for (Index j = 0; j < p; ++j) {
                    if (images[j].empty()) continue;
                    Index key = independent[i].key;
                    K::Exponent b;
                    if (box) {
                        if (key / stride[j] % radix[j] + 1 == radix[j]) continue;
                        key += stride[j];
                        if (visited[key]) continue;
                        visited[key] = true;
                    } else {
                        b = independent[i].b;
                        ++b[j];
                        if (j == axis && b[j] >= exponent) continue;
                        if (!seen.emplace(b, key).second) continue;
                    }
                    K::Row<F> product = multiply(independent[i].normal, j);
                    if (product.empty()) continue;
                    auto t0 = Clock::now();
                    K::Row<F> normal = jacobian.remainder(std::move(product));
                    ms_normal += ms_since(t0);
                    if (!normal.empty()) candidates.push_back({std::move(b), key, std::move(normal)});
                }
                independent[i].normal = K::Row<F>();
            }
            if constexpr (std::is_same_v<F, Rational>)
                std::stable_sort(candidates.begin(), candidates.end(),
                                 [](const Product& a, const Product& b) { return a.normal.size() < b.normal.size(); });
            auto t1 = Clock::now();
            for (auto& c : candidates)
                if (tangent.insert(c.normal)) independent.push_back(std::move(c));
            ms_span += ms_since(t1);
            begin = end;
        }
        if constexpr (std::is_same_v<F, Residue>) if (cache) {
            *cache = {};
            size_t terms = 0;
            for (Index pivot : tangent.e.pivots) terms += tangent.e.row(pivot).size();
            if (terms <= 2000000) {
                cache->degree = mons.cutoff;
                for (Index pivot : tangent.e.pivots) cache->rows.push_back(tangent.e.row(pivot));
            }
        }
        int top = -1;
        for (size_t col = width(); col > 0; --col)
            if (!tangent.occupied(col - 1)) { top = static_cast<int>(mons.degree[(col - 1) / p]); break; }
        // The monomial vectors outside the leading positions of TA_e f + m^D theta:
        // a basis of the quotient (AeNormalFixedXFilt).
        if (free)
            for (size_t col = 0; col < width(); ++col)
                if (!tangent.occupied(col)) free->push_back(static_cast<Index>(col));
        return {width() - jacobian.pivots.size() - tangent.rank(), top};
    }
};

// The first prime above 2^61 dividing no numerator or denominator of f.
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

// Number of nonzero products f^a modulo m^D (a = 0 included): ord f^a is the
// sum of the orders, the initial forms multiply in a domain.
size_t product_count(const Basis& f, unsigned D) {
    std::vector<size_t> counts(D, 0);
    counts[0] = 1;
    for (const auto& component : f) {
        unsigned order = D;
        for (const auto& [e, c] : component) order = std::min<unsigned>(order, total_degree(e).get_ui());
        if (order == 0 || order >= D) continue;
        for (unsigned d = order; d < D; ++d) counts[d] = std::min<size_t>(counts[d] + counts[d - order], size_t(1) << 60);
    }
    size_t total = 0;
    for (auto c : counts) total = std::min<size_t>(total + c, size_t(1) << 60);
    return total;
}

}  // namespace sparse

// One monomial vector x^b e_j of theta(f): component j counted from 1.
Json::Value basis_vector(const std::vector<unsigned long>& e, unsigned component, const std::vector<std::string>& names) {
    Json::Value v(Json::objectValue), exps(Json::arrayValue);
    std::string text;
    for (size_t i = 0; i < e.size(); ++i) {
        exps.append(Json::UInt64(e[i]));
        if (!e[i]) continue;
        if (!text.empty()) text += "*";
        text += names[i];
        if (e[i] > 1) text += "^" + std::to_string(e[i]);
    }
    v["component"] = component + 1;
    v["monomial"] = text.empty() ? "1" : text;
    v["exponents"] = exps;
    return v;
}

template <class Jet>
Json::Value basis_record(const Jet& jet, const std::vector<tm_filt_kernel::Index>& free,
                         const std::vector<std::string>& names) {
    Json::Value basis(Json::arrayValue);
    for (auto col : free) {
        const auto e = jet.mons.exponents(col / jet.p);
        basis.append(basis_vector(std::vector<unsigned long>(e.begin(), e.end()), col % jet.p, names));
    }
    return basis;
}

Json::Value pass_record(const Pass& pass) {
    Json::Value r(Json::objectValue);
    r["D"] = pass.D;
    r["c"] = Json::Int64(pass.c);
    r["top"] = pass.top;
    r["v"] = Json::UInt64(pass.v);
    r["w"] = Json::UInt64(pass.w);
    r["products"] = Json::UInt64(pass.products);
    r["ms_tangent"] = pass.ms_tangent;
    r["ms_products"] = pass.ms_products;
    r["ms_reduce"] = pass.ms_reduce;
    if (!pass.field.empty()) r["field"] = pass.field;
    return r;
}

Json::Value outcome(long code, const std::string& reason) {
    Json::Value result(Json::objectValue);
    result["method"] = "tm_filt";
    result["tm_code"] = Json::Int64(code);
    if (code >= 0) {
        result["finite"] = true;
        result["value"] = std::to_string(code);
        result["status"] = "finite";
    } else {
        result["finite"] = code == -1 ? Json::Value(false) : Json::Value();
        result["value"] = Json::Value();
        result["status"] = code == -1 ? "infinite" : "no_answer";
        result["reason"] = reason;
    }
    return result;
}

}  // namespace

Json::Value ae_codimension_tm_filt(const Basis& f, const std::vector<std::string>& names,
                                   const TmFiltOptions& options) {
    if (f.empty() || names.empty())
        throw std::invalid_argument("Provide at least one source coordinate and one map component.");
    const Powers origin(names.size());
    for (const auto& component : f)
        if (component.count(origin)) throw std::invalid_argument("Each map component must vanish at the origin.");

    const auto started = Clock::now();
    const char* impl = std::getenv("ATLAS_TM_FILT_IMPL");
    const bool use_old = impl && std::string(impl) == "old";
    Germ g;
    g.n = names.size();
    g.p = f.size();
    g.f = f;
    g.jac.assign(g.p, std::vector<Polynomial>(g.n));
    for (size_t j = 0; j < g.p; ++j)
        for (size_t i = 0; i < g.n; ++i) g.jac[j][i] = derivative(f[j], i);
    g.tangent.resize(g.n);
    for (size_t i = 0; i < g.n; ++i)
        for (size_t j = 0; j < g.p; ++j)
            for (const auto& [e, c] : g.jac[j][i]) g.tangent[i].push_back({e, static_cast<unsigned>(j), c});

    Json::Value passes(Json::arrayValue);
    auto finish = [&](Json::Value result) {
        result["passes"] = passes;
        result["elapsed_ms"] = ms_since(started);
        result["target_dimension"] = Json::UInt64(g.p);
        return result;
    };

    try {
        // 1. Finite singularity type: V(f + C) = {0}, C the maximal minors when p <= n.
        Basis fc = f;
        if (g.p <= g.n) for (auto& m : minors(g.jac, g.p, g.n, g.p)) fc.push_back(std::move(m));
        if (local_dimension(fc, names) > 0)
            return finish(outcome(-1, "Not of finite singularity type: V(f, C) is positive dimensional at 0."));

        // 2-3. s, then l and k = dim theta/TK_e f.
        const unsigned s = power_in_ideal(fc, g.n, options);
        const Level level = tk_level(g, s, options);

        // 4. Sigma test (characteristic 0).
        {
            const size_t m = std::min(g.n, g.p);
            long e = static_cast<long>(g.n) - std::labs(static_cast<long>(g.n) - static_cast<long>(g.p)) - 1;
            if (e < 0) e = 0;
            if (e < static_cast<long>(g.n) && local_dimension(minors(g.jac, g.p, g.n, m), names) > e) {
                Json::Value r = outcome(-1, "The critical set has dimension above the one of a germ stable off 0: "
                                            "not A-finite.");
                r["level"] = level.l;
                r["tk_codimension"] = Json::UInt64(level.k);
                return finish(r);
            }
        }

        Json::Value info(Json::objectValue);
        info["level"] = level.l;
        info["tk_codimension"] = Json::UInt64(level.k);
        info["contact_power"] = s;
        auto with_info = [&](Json::Value r, unsigned D) {
            for (const auto& key : info.getMemberNames()) r[key] = info[key];
            r["jet_degree"] = D;
            return finish(r);
        };

        // 5. The certificate needs theta(f) finite over O_p.
        if (g.n <= g.p && local_dimension(f, names) > 0)
            return with_info(outcome(-2, "f is not finite, the certificate does not apply."), 0);
        if (level.k > options.max_quotient)
            return with_info(outcome(-2, "theta/(tf + m^D theta) has dimension at least dim theta/TK_e f = "
                                         + std::to_string(level.k) + " > " + std::to_string(options.max_quotient)), 0);

        // 6. Passes.
        const unsigned l = level.l;
        auto next_level = [l](unsigned D, int top, bool& justenough) {
            unsigned next = top + 1 + l;
            if (top >= static_cast<int>(D) - 1 || justenough) {
                next = std::max(D + l, D + 1 + D / 4);
                justenough = false;
            } else {
                justenough = true;
            }
            return next <= D ? D + 1 : next;
        };
        if (!use_old) {
            namespace K = tm_filt_kernel;
            const auto prime = sparse::screening_prime(f);
            bool modular = prime.has_value();
            sparse::FiltJet<K::Residue>::Shift cache;
            unsigned D = l + 2;
            bool justenough = false;
            std::string fallback;
            try {
                while (true) {
                    Pass pass;
                    pass.D = D;
                    pass.field = modular ? "mod p" : "QQ";
                    pass.products = sparse::product_count(f, D);
                    pass.w = pass.products * g.p;
                    K::Budget work;
                    std::pair<size_t, int> count;
                    Json::Value exact_basis(Json::arrayValue);
                    auto start = Clock::now();
                    if (modular) {
                        try {
                            nmod_init(&K::screen_modulus, *prime);
                            sparse::FiltJet<K::Residue> jet(f, g.n, D, work);
                            pass.v = jet.v();
                            pass.ms_tangent = ms_since(start);
                            if (pass.v > options.max_quotient) {
                                pass.guard = "theta/(tf + m^" + std::to_string(D) + " theta) has dimension "
                                             + std::to_string(pass.v) + " > " + std::to_string(options.max_quotient);
                            } else {
                                start = Clock::now();
                                count = jet.tangent(&cache);
                            }
                        } catch (const K::UnluckyPrime&) {
                            modular = false;
                            cache = {};
                            continue;
                        }
                    } else {
                        sparse::FiltJet<K::Rational> jet(f, g.n, D, work);
                        pass.v = jet.v();
                        pass.ms_tangent = ms_since(start);
                        if (pass.v > options.max_quotient) {
                            pass.guard = "theta/(tf + m^" + std::to_string(D) + " theta) has dimension "
                                         + std::to_string(pass.v) + " > " + std::to_string(options.max_quotient);
                        } else {
                            start = Clock::now();
                            std::vector<K::Index> free;
                            count = jet.tangent(nullptr, &free);
                            exact_basis = basis_record(jet, free, names);
                        }
                    }
                    if (!pass.guard.empty()) {
                        passes.append(pass_record(pass));
                        Json::Value r = outcome(-2, pass.guard);
                        r["impl"] = "new";
                        return with_info(r, D);
                    }
                    pass.ms_reduce = ms_since(start);
                    pass.c = static_cast<long>(count.first);
                    pass.top = count.second;
                    passes.append(pass_record(pass));
                    if (pass.top < static_cast<int>(D) - static_cast<int>(l)) {
                        if (!modular) {
                            Json::Value r = outcome(pass.c, "");
                            r["impl"] = "new";
                            r["certificate"] = "top_QQ(D) < D - l on the exact pass at D";
                            r["normal_basis"] = exact_basis;
                            return with_info(r, D);
                        }
                        // Transfer to QQ through the exact prefix at level d.
                        const unsigned d = static_cast<unsigned>(pass.top + 1);
                        long exact = 0;
                        start = Clock::now();
                        double ms_prefix_jacobian = 0, ms_prefix_normal = 0, ms_prefix_span = 0;
                        // The basis comes from the exact prefix: every monomial vector of degree
                        // >= d lies in TA_e f, so a basis modulo m^d theta is a basis of N A_e f.
                        Json::Value prefix_basis(Json::arrayValue);
                        if (d > 0) {
                            K::Budget prefix_work;
                            sparse::FiltJet<K::Rational> below(f, g.n, d, prefix_work);
                            ms_prefix_jacobian = ms_since(start);
                            std::vector<K::Index> free;
                            exact = static_cast<long>(below.tangent(nullptr, &free).first);
                            prefix_basis = basis_record(below, free, names);
                            ms_prefix_normal = below.ms_normal;
                            ms_prefix_span = below.ms_span;
                        }
                        const double ms_prefix = ms_since(start);
                        if (exact == pass.c) {
                            Json::Value r = outcome(pass.c, "");
                            r["impl"] = "new";
                            r["certificate"] = "top_p(D) < D - l and c_QQ(top_p + 1) = c_p(D), hence top_QQ(D) < D - l";
                            r["prefix_degree"] = d;
                            r["normal_basis"] = prefix_basis;
                            r["ms_prefix"] = ms_prefix;
                            r["ms_prefix_jacobian"] = ms_prefix_jacobian;
                            r["ms_prefix_normal_forms"] = ms_prefix_normal;
                            r["ms_prefix_span"] = ms_prefix_span;
                            return with_info(r, D);
                        }
                        // Unlucky prime: redo this level over QQ.
                        modular = false;
                        cache = {};
                        continue;
                    }
                    if (options.max_resident_bytes && resident_bytes() > options.max_resident_bytes) {
                        Json::Value r = outcome(-2, "More than " + std::to_string(options.max_resident_bytes >> 20)
                                                    + " MB resident and not certified at degree " + std::to_string(D)
                                                    + " (the germ may not be A-finite).");
                        r["impl"] = "new";
                        return with_info(r, D);
                    }
                    D = next_level(D, pass.top, justenough);
                }
            } catch (const K::JetLimit&) {
                fallback = "step budget of the sparse jets";
            } catch (const std::bad_alloc&) {
                fallback = "allocation failure in the sparse jets";
            }
            // Only a limit of the sparse kernel reaches this point: the old implementation decides.
            info["fallback"] = fallback;
            passes = Json::Value(Json::arrayValue);
        }
        unsigned D = l + 2;
        bool justenough = false;
        while (true) {
            const Pass pass = filt_core(g, D, options);
            passes.append(pass_record(pass));
            if (!pass.guard.empty()) return with_info(outcome(-2, pass.guard), D);
            if (pass.top < static_cast<int>(D) - static_cast<int>(l)) {
                Json::Value r = outcome(pass.c, "");
                r["impl"] = "old";
                Json::Value basis(Json::arrayValue);
                for (const auto& [e, j] : pass.basis) basis.append(basis_vector(e, j, names));
                r["normal_basis"] = basis;
                return with_info(r, D);
            }
            if (options.max_resident_bytes && resident_bytes() > options.max_resident_bytes)
                return with_info(outcome(-2, "More than " + std::to_string(options.max_resident_bytes >> 20)
                                             + " MB resident and not certified at degree " + std::to_string(D)
                                             + " (the germ may not be A-finite)."), D);
            D = next_level(D, pass.top, justenough);
        }
    } catch (const SizeLimit& limit) {
        return finish(outcome(-2, std::string("Size limit of the Atlas jet space: ") + limit.what() + "."));
    }
}

}  // namespace atlas::local
