// Graded Jacobian rings of projective hypersurfaces over QQ, their
// multiplication maps, the classes of complete intersection algebraic cycles
// and exact certificates for ranks, kernels, relations and intersections.
//
// A context prepares F once: its exact partial derivatives, the reduced
// grevlex basis of the Jacobian ideal J = (dF/dx_0, ..., dF/dx_{N-1}) and the
// smoothness evidence read from that basis. Every later operation reuses it.
// The algorithms, conventions and scope are described in
// native/cohomology-algorithms.md.
#include "groebner.hpp"

#include <flint/fmpq.h>
#include <flint/fmpq_mpoly.h>
#include <flint/fmpz_mat.h>
#include <flint/nmod.h>
#include <flint/nmod_mat.h>

#include "device_matrix.hpp"
#include "device_rational.hpp"
#include <flint/ulong_extras.h>
#include <json/json.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace atlas::jacobian {
namespace {

// Theorem 1.1 and Corollary 8.1(ii) of R. Villaflor Loyola, "Periods of
// complete intersection algebraic cycles", Manuscripta Math. (2021),
// arXiv:1812.03964v5, with the row order H = (f_1, g_1, ..., f_{p+1}, g_{p+1}).
constexpr const char* CONVENTION = "villaflor-ci-v1";
constexpr const char* BASIS_ORDER = "grevlex-standard-monomials-decreasing";
constexpr int CERTIFICATE_VERSION = 1;
constexpr size_t DENSE_ENTRY_LIMIT = 16000000;   // rational entries of one dense elimination
constexpr size_t MONOMIAL_VISIT_LIMIT = 50000000;  // exponent vectors visited to list one graded piece

struct Failure : std::runtime_error {
    std::string code;
    Failure(std::string c, const std::string& message) : std::runtime_error(message), code(std::move(c)) {}
};
[[noreturn]] void invalid(const std::string& message) { throw Failure("invalid_input", message); }
[[noreturn]] void unsupported(const std::string& message) { throw Failure("unsupported", message); }
[[noreturn]] void internal(const std::string& message) { throw Failure("internal_error", message); }

void tick(size_t& counter) {
    if ((++counter & 0x3ff) == 0) check_deadline();
}

// ---------------------------------------------------------------------------
// Exact rational scalars and polynomials.

struct Q {
    fmpq_t v;
    Q() { fmpq_init(v); }
    Q(long a, ulong b = 1) { fmpq_init(v); fmpq_set_si(v, a, b); }
    Q(const Q& other) { fmpq_init(v); fmpq_set(v, other.v); }
    Q(Q&& other) noexcept { fmpq_init(v); fmpq_swap(v, other.v); }
    Q& operator=(Q other) noexcept { fmpq_swap(v, other.v); return *this; }
    ~Q() { fmpq_clear(v); }
    bool zero() const { return fmpq_is_zero(v); }
    std::string str() const {
        char* text = fmpq_get_str(nullptr, 10, v);
        std::string out(text);
        flint_free(text);
        return out;
    }
};

void divide_by(Q& out, const Q& value, long d) {
    Z divisor;
    fmpz_set_si(&divisor.v, d);
    fmpq_div_fmpz(out.v, value.v, &divisor.v);
}

bool decimal(const std::string& s, bool sign) {
    size_t start = sign && !s.empty() && (s[0] == '-' || s[0] == '+') ? 1 : 0;
    if (start == s.size()) return false;
    return std::all_of(s.begin() + static_cast<long>(start), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}

Q read_q(const std::string& text) {
    const size_t slash = text.find('/');
    const std::string top = text.substr(0, slash);
    const std::string bottom = slash == std::string::npos ? "1" : text.substr(slash + 1);
    if (!decimal(top, true) || !decimal(bottom, false)) invalid("Invalid rational number " + text + ".");
    Z a, b;
    fmpz_set_str(&a.v, top[0] == '+' ? top.c_str() + 1 : top.c_str(), 10);
    fmpz_set_str(&b.v, bottom.c_str(), 10);
    if (fmpz_is_zero(&b.v)) invalid("A rational number has a zero denominator.");
    Q q;
    fmpq_set_fmpz_frac(q.v, &a.v, &b.v);
    return q;
}

Q json_q(const Json::Value& value) {
    if (value.isString()) return read_q(value.asString());
    if (value.isInt64()) return Q(static_cast<long>(value.asInt64()));
    invalid("Expected a rational number written as a string.");
}

struct Space {
    int n;
    fmpq_mpoly_ctx_t ctx;
    explicit Space(int variables) : n(variables) { fmpq_mpoly_ctx_init(ctx, variables, ORD_DEGREVLEX); }
    ~Space() { fmpq_mpoly_ctx_clear(ctx); }
    Space(const Space&) = delete;
    Space& operator=(const Space&) = delete;
};

using Exp = std::vector<ulong>;

struct QP {
    const Space* S;
    fmpq_mpoly_t p;
    explicit QP(const Space& space) : S(&space) { fmpq_mpoly_init(p, S->ctx); }
    QP(const QP& other) : S(other.S) { fmpq_mpoly_init(p, S->ctx); fmpq_mpoly_set(p, other.p, S->ctx); }
    QP(QP&& other) noexcept : S(other.S) { fmpq_mpoly_init(p, S->ctx); fmpq_mpoly_swap(p, other.p, S->ctx); }
    QP& operator=(const QP& other) {
        if (this != &other) fmpq_mpoly_set(p, other.p, S->ctx);
        return *this;
    }
    QP& operator=(QP&& other) noexcept {
        fmpq_mpoly_swap(p, other.p, S->ctx);
        return *this;
    }
    ~QP() { fmpq_mpoly_clear(p, S->ctx); }
    bool zero() const { return fmpq_mpoly_is_zero(p, S->ctx); }
    slong length() const { return fmpq_mpoly_length(p, S->ctx); }
    Exp exponent(slong i) const {
        Exp e(static_cast<size_t>(S->n));
        fmpq_mpoly_get_term_exp_ui(e.data(), p, i, S->ctx);
        return e;
    }
    Q coefficient(slong i) const {
        Q c;
        fmpq_mpoly_get_term_coeff_fmpq(c.v, p, i, S->ctx);
        return c;
    }
};

QP operator+(const QP& a, const QP& b) { QP r(*a.S); fmpq_mpoly_add(r.p, a.p, b.p, a.S->ctx); return r; }
QP operator-(const QP& a, const QP& b) { QP r(*a.S); fmpq_mpoly_sub(r.p, a.p, b.p, a.S->ctx); return r; }
QP operator*(const QP& a, const QP& b) { QP r(*a.S); fmpq_mpoly_mul(r.p, a.p, b.p, a.S->ctx); return r; }
QP scaled(const QP& a, const Q& c) { QP r(*a.S); fmpq_mpoly_scalar_mul_fmpq(r.p, a.p, c.v, a.S->ctx); return r; }
bool equal(const QP& a, const QP& b) { return fmpq_mpoly_equal(a.p, b.p, a.S->ctx); }
QP derivative(const QP& a, int v) { QP r(*a.S); fmpq_mpoly_derivative(r.p, a.p, v, a.S->ctx); return r; }

QP constant(const Space& S, const Q& c) { QP r(S); fmpq_mpoly_set_fmpq(r.p, c.v, S.ctx); return r; }

// Pushed terms leave the content of an fmpq_mpoly unnormalized; arithmetic and
// equality need the canonical form that combine_like_terms restores.
void canonical(QP& f) {
    fmpq_mpoly_sort_terms(f.p, f.S->ctx);
    fmpq_mpoly_combine_like_terms(f.p, f.S->ctx);
}

QP monomial(const Space& S, const Exp& e, const Q& c) {
    QP r(S);
    if (!c.zero()) fmpq_mpoly_push_term_fmpq_ui(r.p, c.v, e.data(), S.ctx);
    canonical(r);
    return r;
}

ulong total(const Exp& e) {
    ulong s = 0;
    for (ulong x : e) s += x;
    return s;
}

// -1 for zero and -2 for an inhomogeneous polynomial.
long homogeneous_degree(const QP& f) {
    if (f.zero()) return -1;
    const ulong d = total(f.exponent(0));
    for (slong i = 1; i < f.length(); ++i)
        if (total(f.exponent(i)) != d) return -2;
    return static_cast<long>(d);
}

bool divides(const Exp& a, const Exp& b) {
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] > b[i]) return false;
    return true;
}

// A polynomial row: terms separated by ';', each "coefficient e_0 ... e_{n-1}".
QP read_row(const Space& S, const std::string& text) {
    QP f(S);
    if (text.find_first_not_of(" \t") == std::string::npos) return f;
    Exp e(static_cast<size_t>(S.n));
    size_t start = 0;
    while (true) {
        size_t stop = text.find(';', start);
        if (stop == std::string::npos) stop = text.size();
        std::istringstream term(text.substr(start, stop - start));
        std::string word;
        if (!(term >> word)) invalid("A polynomial row has an empty term.");
        const Q c = read_q(word);
        for (int v = 0; v < S.n; ++v) {
            if (!(term >> word) || !decimal(word, false)) invalid("A polynomial term needs one exponent per coordinate.");
            if (word.size() > 6 || std::stoul(word) > MAX_DEGREE) throw Limit("Exponent out of range.");
            e[static_cast<size_t>(v)] = std::stoul(word);
        }
        if (term >> word) invalid("A polynomial term has more exponents than coordinates.");
        if (!c.zero()) fmpq_mpoly_push_term_fmpq_ui(f.p, c.v, e.data(), S.ctx);
        if (stop == text.size()) break;
        start = stop + 1;
    }
    canonical(f);
    if (!f.zero() && total(f.exponent(0)) > MAX_DEGREE) throw Limit("Degree out of range.");
    return f;
}

std::string write_row(const QP& f) {
    std::string out;
    for (slong i = 0; i < f.length(); ++i) {
        if (i) out += ';';
        out += f.coefficient(i).str();
        for (ulong x : f.exponent(i)) {
            out += ' ';
            out += std::to_string(x);
        }
    }
    return out;
}

std::string monomial_row(const Exp& e) {
    std::string out = "1";
    for (ulong x : e) {
        out += ' ';
        out += std::to_string(x);
    }
    return out;
}

QP json_row(const Space& S, const Json::Value& value, const char* what) {
    if (!value.isString()) invalid(std::string(what) + " must be a polynomial row string.");
    return read_row(S, value.asString());
}

// ---------------------------------------------------------------------------
// The packed polynomials of the Groebner engine. Their value is P*num/den.

Poly to_engine(const Ring& R, const QP& f, Z& num, Z& den) {
    const slong n = f.length();
    fmpz_one(&den.v);
    std::vector<Q> coefficients;
    coefficients.reserve(static_cast<size_t>(n));
    for (slong i = 0; i < n; ++i) {
        coefficients.push_back(f.coefficient(i));
        fmpz_lcm(&den.v, &den.v, fmpq_denref(coefficients.back().v));
    }
    const int S = R.stride;
    std::vector<u64> monomials(static_cast<size_t>(n) * S);
    std::vector<long> powers(static_cast<size_t>(R.n));
    for (slong i = 0; i < n; ++i) {
        const Exp e = f.exponent(i);
        for (int v = 0; v < R.n; ++v) powers[static_cast<size_t>(v)] = static_cast<long>(e[static_cast<size_t>(v)]);
        R.pack(monomials.data() + i * S, powers.data());
    }
    std::vector<size_t> order(static_cast<size_t>(n));
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t x, size_t y) {
        return R.compare(monomials.data() + x * S, monomials.data() + y * S) > 0;
    });
    Poly P;
    P.c.resize(static_cast<size_t>(n));
    P.m.reserve(static_cast<size_t>(n) * S);
    Z factor;
    for (size_t k = 0; k < order.size(); ++k) {
        const size_t i = order[k];
        P.m.insert(P.m.end(), monomials.data() + i * S, monomials.data() + (i + 1) * S);
        fmpz_divexact(&factor.v, &den.v, fmpq_denref(coefficients[i].v));
        fmpz_mul(&P.c[k].v, &factor.v, fmpq_numref(coefficients[i].v));
    }
    fmpz_one(&num.v);
    if (!P.empty()) primitive(P, &num.v);
    return P;
}

void from_engine(const Ring& R, const Poly& P, const fmpz* num, const fmpz* den, QP& out) {
    fmpq_mpoly_zero(out.p, out.S->ctx);
    std::vector<long> powers(static_cast<size_t>(R.n));
    Exp e(static_cast<size_t>(R.n));
    Q c;
    Z top;
    for (size_t i = 0; i < P.size(); ++i) {
        R.unpack(P.m.data() + i * R.stride, powers.data());
        for (int v = 0; v < R.n; ++v) e[static_cast<size_t>(v)] = static_cast<ulong>(powers[static_cast<size_t>(v)]);
        fmpz_mul(&top.v, &P.c[i].v, num);
        fmpq_set_fmpz_frac(c.v, &top.v, den);
        fmpq_mpoly_push_term_fmpq_ui(out.p, c.v, e.data(), out.S->ctx);
    }
    canonical(out);
}

// The reduced grevlex basis of a homogeneous ideal and the numerator of the
// Hilbert series of its leading ideal over (1-t)^n.
struct Basis {
    Ring R;
    std::unique_ptr<Engine> engine;
    std::vector<Exp> leads;
    std::vector<Z> numerator;
    bool unit = false;
    bool monomial = false;   // every basis element is a monomial
};

std::vector<Z> numerator_of(const std::vector<Exp>& leads, int n) {
    std::vector<uint16_t> flat;
    for (const Exp& e : leads)
        for (ulong x : e) flat.push_back(static_cast<uint16_t>(x));
    return hilbert_numerator(std::move(flat), n);
}

Basis groebner_basis(const Space& S, const std::vector<QP>& generators) {
    Basis B;
    B.R.init(S.n, 0);
    B.engine = std::make_unique<Engine>();
    B.engine->R = B.R;
    std::vector<Poly> input;
    Z num, den;
    for (const QP& g : generators)
        if (!g.zero()) input.push_back(to_engine(B.R, g, num, den));
    B.engine->compute(input, 0);
    B.monomial = true;
    std::vector<long> powers(static_cast<size_t>(S.n));
    for (const Element& element : B.engine->G) {
        B.R.unpack(element.p.m.data(), powers.data());
        Exp e(static_cast<size_t>(S.n));
        for (int v = 0; v < S.n; ++v) e[static_cast<size_t>(v)] = static_cast<ulong>(powers[static_cast<size_t>(v)]);
        if (total(e) == 0) B.unit = true;
        B.leads.push_back(std::move(e));
        if (element.p.size() != 1) B.monomial = false;
    }
    if (!B.unit) B.numerator = numerator_of(B.leads, S.n);
    return B;
}

// The Krull dimension of S/I and its multiplicity, from the Hilbert numerator.
void dimension_and_degree(const std::vector<Z>& numerator, int n, long& dimension, Z& degree) {
    std::vector<Z> q = numerator;
    int k = 0;
    while (true) {
        Z sum;
        for (const Z& c : q) fmpz_add(&sum.v, &sum.v, &c.v);
        if (!fmpz_is_zero(&sum.v) || q.empty()) {
            fmpz_set(&degree.v, &sum.v);
            break;
        }
        // q = (1 - t) r with r_i the partial sums of q.
        std::vector<Z> r(q.size() - 1);
        Z partial;
        for (size_t i = 0; i + 1 < q.size(); ++i) {
            fmpz_add(&partial.v, &partial.v, &q[i].v);
            fmpz_set(&r[i].v, &partial.v);
        }
        q.swap(r);
        ++k;
    }
    dimension = n - k;
}

// ---------------------------------------------------------------------------
// Polynomial determinants by expansion along rows over column subsets.

template<class Reduce>
std::map<uint32_t, QP> minors(const Space& S, const std::vector<std::vector<QP>>& rows, size_t columns,
                              size_t row_count, Reduce&& reduce) {
    if (columns > 24) throw Limit("Too many columns for an exact polynomial determinant.");
    std::map<uint32_t, QP> level;
    level.emplace(0u, constant(S, Q(1)));
    size_t work = 0;
    for (size_t k = 0; k < row_count; ++k) {
        std::map<uint32_t, QP> next;
        for (const auto& [mask, value] : level) {
            for (size_t j = 0; j < columns; ++j) {
                const uint32_t bit = 1u << j;
                if (mask & bit) continue;
                tick(work);
                if (rows[k][j].zero() || value.zero()) {
                    next.emplace(mask | bit, QP(S));
                    continue;
                }
                // Expansion of the minor on rows 0..k and columns mask|bit
                // along its last row: the sign is that of k plus the position of j.
                const int position = __builtin_popcount(mask & (bit - 1));
                QP term = rows[k][j] * value;
                if ((k + static_cast<size_t>(position)) % 2) fmpq_mpoly_neg(term.p, term.p, S.ctx);
                auto [it, fresh] = next.emplace(mask | bit, QP(S));
                (void)fresh;
                it->second = it->second + term;
            }
        }
        for (auto& [mask, value] : next) reduce(value);
        level.swap(next);
    }
    return level;
}

QP determinant_of(const Space& S, const std::vector<std::vector<QP>>& rows) {
    const size_t n = rows.size();
    auto level = minors(S, rows, n, n, [](QP&) {});
    if (n == 0) return constant(S, Q(1));
    return level.at((n == 32 ? 0u : (1u << n)) - 1u);
}

// ---------------------------------------------------------------------------
// Exact rational matrices given by sparse columns, their echelon form and the
// independent rank certificate: A = A[:, J] B proves rank <= r, and a nonzero
// determinant of the clearing of A[I, J] modulo a prime proves rank >= r.

using Entry = std::pair<size_t, Q>;
using Sparse = std::vector<Entry>;

struct Matrix {
    size_t rows = 0, cols = 0;
    std::vector<Sparse> columns;
};

struct RankData {
    size_t rank = 0;
    std::vector<size_t> pivots;      // J
    std::vector<size_t> pivot_rows;  // I
    std::vector<Sparse> coefficients;  // B, one sparse row per pivot
    ulong prime = 0;
};

// Row-scaled integer matrix: the rows of A multiplied by the lcm of their denominators.
void integer_rows(const Matrix& A, fmpz_mat_t M) {
    std::vector<Z> scale(A.rows);
    for (Z& s : scale) fmpz_one(&s.v);
    for (const Sparse& column : A.columns)
        for (const auto& [i, q] : column) fmpz_lcm(&scale[i].v, &scale[i].v, fmpq_denref(q.v));
    Z factor;
    for (size_t j = 0; j < A.cols; ++j)
        for (const auto& [i, q] : A.columns[j]) {
            fmpz_divexact(&factor.v, &scale[i].v, fmpq_denref(q.v));
            fmpz_mul(fmpz_mat_entry(M, static_cast<slong>(i), static_cast<slong>(j)), &factor.v, fmpq_numref(q.v));
        }
}

void check_dense(size_t rows, size_t cols) {
    if (rows && cols && rows > DENSE_ENTRY_LIMIT / cols)
        throw Limit("The exact elimination of this " + std::to_string(rows) + " by " + std::to_string(cols) +
                    " matrix exceeds the dense entry limit.");
}

std::vector<size_t> echelon_pivots(fmpz_mat_t M, slong rank) {
    std::vector<size_t> pivots;
    for (slong k = 0; k < rank; ++k)
        for (slong j = 0; j < fmpz_mat_ncols(M); ++j)
            if (!fmpz_is_zero(fmpz_mat_entry(M, k, j))) {
                pivots.push_back(static_cast<size_t>(j));
                break;
            }
    return pivots;
}

// a/b modulo p; false when p divides the denominator b.
bool residue(const Q& q, ulong p, nmod_t mod, ulong& out) {
    const ulong b = fmpz_fdiv_ui(fmpq_denref(q.v), p);
    if (b == 0) return false;
    out = nmod_mul(fmpz_fdiv_ui(fmpq_numref(q.v), p), n_invmod(b, p), mod);
    return true;
}

// The image modulo p of the submatrix of A on the given rows and columns
// (all of them for empty lists); false when p divides a denominator.
bool matrix_residue(const Matrix& A, const std::vector<size_t>& rows, const std::vector<size_t>& cols, ulong p,
                    nmod_mat_t out) {
    nmod_t mod;
    nmod_init(&mod, p);
    std::vector<long> position(A.rows, -1);
    if (rows.empty()) for (size_t i = 0; i < A.rows; ++i) position[i] = static_cast<long>(i);
    else for (size_t a = 0; a < rows.size(); ++a) position[rows[a]] = static_cast<long>(a);
    const size_t width = cols.empty() ? A.cols : cols.size();
    for (size_t b = 0; b < width; ++b) {
        const size_t j = cols.empty() ? b : cols[b];
        for (const auto& [i, q] : A.columns[j]) {
            ulong value;
            if (!residue(q, p, mod, value)) return false;
            if (position[i] >= 0) nmod_mat_entry(out, position[i], static_cast<slong>(b)) = value;
        }
    }
    return true;
}

// det(A[I, J]) modulo p. Reduction modulo a prime not dividing any denominator
// is a ring map from the p-integral rationals, so a nonzero result proves det != 0.
// Returns 0 when p divides a denominator of the minor.
ulong minor_residue(const Matrix& A, const std::vector<size_t>& I, const std::vector<size_t>& J, ulong p) {
    const slong r = static_cast<slong>(I.size());
    if (r == 0) return 1;
    nmod_mat_t image;
    nmod_mat_init(image, r, r, p);
    ulong det = 0;
    // Only the selected columns are reduced; rows outside I are skipped by position.
    if (matrix_residue(A, I, J, p, image)) det = modular::det(image);
    nmod_mat_clear(image);
    return det;
}

std::vector<size_t> nmod_pivots(nmod_mat_t M, slong rank) {
    std::vector<size_t> pivots;
    for (slong k = 0; k < rank; ++k)
        for (slong j = 0; j < M->c; ++j)
            if (nmod_mat_entry(M, k, j)) {
                pivots.push_back(static_cast<size_t>(j));
                break;
            }
    return pivots;
}

// A full rank found modulo p is certified at once: the minor proves rank >= r
// and r = min(rows, columns) bounds it above. Returns false otherwise.
bool modular_full_rank(const Matrix& A, RankData& out) {
    ulong p = UWORD(1) << 61;
    for (int attempt = 0; attempt < 8; ++attempt) {
        p = n_nextprime(p, 1);
        nmod_mat_t M;
        nmod_mat_init(M, static_cast<slong>(A.rows), static_cast<slong>(A.cols), p);
        if (!matrix_residue(A, {}, {}, p, M)) {
            nmod_mat_clear(M);
            continue;
        }
        const slong rank = modular::rref(M);
        check_deadline();
        if (static_cast<size_t>(rank) != std::min(A.rows, A.cols)) {
            nmod_mat_clear(M);
            return false;
        }
        out.rank = static_cast<size_t>(rank);
        out.pivots = nmod_pivots(M, rank);
        nmod_mat_clear(M);
        nmod_mat_t T;
        nmod_mat_init(T, rank, static_cast<slong>(A.rows), p);
        nmod_mat_t C;
        nmod_mat_init(C, static_cast<slong>(A.rows), rank, p);
        matrix_residue(A, {}, out.pivots, p, C);
        nmod_mat_transpose(T, C);
        modular::rref(T);
        out.pivot_rows = nmod_pivots(T, rank);
        nmod_mat_clear(T);
        nmod_mat_clear(C);
        if (out.rank == A.cols)
            for (size_t k = 0; k < out.rank; ++k) out.coefficients.push_back(Sparse{{k, Q(1)}});
        out.prime = p;
        return minor_residue(A, out.pivot_rows, out.pivots, p) != 0;
    }
    return false;
}

// With exact = false a full rank may be certified modularly, leaving B empty
// when the row count already bounds the rank.
RankData analyze(const Matrix& A, bool exact = true) {
    RankData out;
    if (!A.rows || !A.cols) return out;
    if (!exact && modular_full_rank(A, out)) return out;
    out = RankData();
    check_dense(A.rows, A.cols);
    fmpz_mat_t M, R;
    fmpz_mat_init(M, static_cast<slong>(A.rows), static_cast<slong>(A.cols));
    fmpz_mat_init(R, static_cast<slong>(A.rows), static_cast<slong>(A.cols));
    integer_rows(A, M);
    Z den;
    const slong rank = rational::rref(R, &den.v, M);
    check_deadline();
    out.rank = static_cast<size_t>(rank);
    out.pivots = echelon_pivots(R, rank);
    Q q;
    for (slong k = 0; k < rank; ++k) {
        Sparse row;
        for (slong j = 0; j < fmpz_mat_ncols(R); ++j) {
            const fmpz* x = fmpz_mat_entry(R, k, j);
            if (fmpz_is_zero(x)) continue;
            fmpq_set_fmpz_frac(q.v, x, &den.v);
            row.emplace_back(static_cast<size_t>(j), q);
        }
        out.coefficients.push_back(std::move(row));
    }
    // Independent rows of C = A[:, J], from the echelon form of its transpose.
    if (rank > 0) {
        fmpz_mat_t T, U;
        fmpz_mat_init(T, rank, static_cast<slong>(A.rows));
        fmpz_mat_init(U, rank, static_cast<slong>(A.rows));
        for (slong k = 0; k < rank; ++k)
            for (slong i = 0; i < static_cast<slong>(A.rows); ++i)
                fmpz_set(fmpz_mat_entry(T, k, i), fmpz_mat_entry(M, i, static_cast<slong>(out.pivots[static_cast<size_t>(k)])));
        Z unused;
        const slong again = rational::rref(U, &unused.v, T);
        if (again != rank) internal("The pivot columns of a matrix lost rank.");
        out.pivot_rows = echelon_pivots(U, rank);
        fmpz_mat_clear(T);
        fmpz_mat_clear(U);
    }
    fmpz_mat_clear(M);
    fmpz_mat_clear(R);
    ulong p = UWORD(1) << 61;
    for (int attempt = 0; attempt < 64; ++attempt) {
        p = n_nextprime(p, 1);
        if (minor_residue(A, out.pivot_rows, out.pivots, p) != 0) {
            out.prime = p;
            return out;
        }
    }
    internal("No prime certified the selected minor.");
}

// The coefficient rows of B regrouped by column: entry (pivot k, B[k][j]) in column j.
std::vector<Sparse> coefficient_columns(const RankData& data, size_t cols) {
    std::vector<Sparse> out(cols);
    for (size_t k = 0; k < data.coefficients.size(); ++k)
        for (const auto& [j, b] : data.coefficients[k]) {
            if (j >= cols) invalid("A coefficient column is out of range.");
            out[j].emplace_back(k, b);
        }
    return out;
}

std::vector<Sparse> kernel_of(const Matrix& A, const RankData& data) {
    std::vector<bool> pivot(A.cols, false);
    for (size_t j : data.pivots) pivot[j] = true;
    const std::vector<Sparse> columns = coefficient_columns(data, A.cols);
    std::vector<Sparse> kernel;
    Q value;
    for (size_t f = 0; f < A.cols; ++f) {
        if (pivot[f]) continue;
        Sparse v;
        for (const auto& [t, b] : columns[f]) {
            fmpq_neg(value.v, b.v);
            v.emplace_back(data.pivots[t], value);
        }
        v.emplace_back(f, Q(1));
        std::sort(v.begin(), v.end(), [](const Entry& x, const Entry& y) { return x.first < y.first; });
        kernel.push_back(std::move(v));
    }
    return kernel;
}

// A times a sparse vector.
std::vector<Q> times(const Matrix& A, const Sparse& x) {
    std::vector<Q> y(A.rows);
    Q t;
    for (const auto& [j, c] : x) {
        if (j >= A.cols) invalid("A vector index exceeds the matrix width.");
        for (const auto& [i, a] : A.columns[j]) {
            fmpq_mul(t.v, a.v, c.v);
            fmpq_add(y[i].v, y[i].v, t.v);
        }
    }
    return y;
}

bool same_column(const std::vector<Q>& y, const Sparse& column, size_t rows) {
    std::vector<bool> seen(rows, false);
    for (const auto& [i, a] : column) {
        if (!fmpq_equal(y[i].v, a.v)) return false;
        seen[i] = true;
    }
    for (size_t i = 0; i < rows; ++i)
        if (!seen[i] && !y[i].zero()) return false;
    return true;
}

// The certificate checks, independent of the elimination that found them.
std::string verify_rank(const Matrix& A, const RankData& data) {
    const size_t r = data.rank;
    if (data.pivots.size() != r || data.pivot_rows.size() != r)
        return "The certificate does not list r pivot columns and r pivot rows.";
    // Without coefficient rows the claim must already be bounded by the row count.
    const bool trivial_upper = data.coefficients.empty() && r == A.rows;
    if (data.coefficients.size() != r && !trivial_upper)
        return "The certificate does not give the coefficients of every column in the pivot columns.";
    for (size_t k = 0; k < r; ++k) {
        if (data.pivots[k] >= A.cols || data.pivot_rows[k] >= A.rows) return "A pivot index is out of range.";
        if (k && (data.pivots[k] <= data.pivots[k - 1] || data.pivot_rows[k] <= data.pivot_rows[k - 1]))
            return "Pivot indices must increase.";
    }
    for (const Sparse& row : data.coefficients)
        for (const auto& [col, b] : row)
            if (col >= A.cols) return "A coefficient column is out of range.";
    // Upper bound: every column of A is the combination of the pivot columns given by B.
    const std::vector<Sparse> columns = coefficient_columns(data, A.cols);
    for (size_t j = 0; j < (trivial_upper ? 0 : A.cols); ++j) {
        Sparse x;
        for (const auto& [k, b] : columns[j]) x.emplace_back(data.pivots[k], b);
        std::sort(x.begin(), x.end(), [](const Entry& a, const Entry& b) { return a.first < b.first; });
        if (!same_column(times(A, x), A.columns[j], A.rows))
            return "Column " + std::to_string(j) + " differs from the combination of the pivot columns.";
    }
    // Lower bound: a nonzero minor.
    if (r > 0) {
        if (data.prime < 3 || !n_is_prime(data.prime)) return "The certificate modulus is not a prime.";
        if (minor_residue(A, data.pivot_rows, data.pivots, data.prime) == 0)
            return "The selected minor vanishes modulo the certificate prime, or the prime divides one of its denominators.";
    }
    return "";
}

std::string verify_kernel(const Matrix& A, const RankData& data, const std::vector<Sparse>& kernel) {
    if (std::string reason = verify_rank(A, data); !reason.empty()) return reason;
    if (kernel.size() != A.cols - data.rank) return "The kernel basis does not have n - rank vectors.";
    std::vector<bool> pivot(A.cols, false);
    for (size_t j : data.pivots) pivot[j] = true;
    std::vector<size_t> free;
    for (size_t j = 0; j < A.cols; ++j)
        if (!pivot[j]) free.push_back(j);
    for (size_t t = 0; t < kernel.size(); ++t) {
        for (const Q& y : times(A, kernel[t]))
            if (!y.zero()) return "A kernel vector is not annihilated by the matrix.";
        // Independence: the free coordinates of the basis form the identity.
        for (size_t s = 0; s < free.size(); ++s) {
            Q value;
            for (const auto& [j, c] : kernel[t])
                if (j == free[s]) value = c;
            if (!fmpq_equal_si(value.v, s == t ? 1 : 0)) return "The free coordinates of the kernel basis are not the identity.";
        }
    }
    return "";
}

// ---------------------------------------------------------------------------
// JSON encodings of sparse vectors and matrices.

Json::Value sparse_json(const Sparse& v) {
    Json::Value out(Json::arrayValue);
    for (const auto& [i, q] : v) {
        Json::Value item(Json::arrayValue);
        item.append(static_cast<Json::UInt64>(i));
        item.append(q.str());
        out.append(item);
    }
    return out;
}

Sparse read_sparse(const Json::Value& value, size_t length) {
    if (!value.isArray()) invalid("A sparse vector must be an array of [index, value] pairs.");
    Sparse v;
    for (const auto& item : value) {
        if (!item.isArray() || item.size() != 2 || !item[0].isUInt64()) invalid("A sparse entry must be [index, value].");
        const size_t i = item[0].asUInt64();
        if (i >= length) invalid("A sparse index is out of range.");
        if (!v.empty() && i <= v.back().first) invalid("Sparse indices must increase.");
        Q q = json_q(item[1]);
        if (!q.zero()) v.emplace_back(i, std::move(q));
    }
    return v;
}

Json::Value matrix_json(const Matrix& A) {
    Json::Value out;
    out["rows"] = static_cast<Json::UInt64>(A.rows);
    out["columns"] = static_cast<Json::UInt64>(A.cols);
    Json::Value columns(Json::arrayValue);
    for (const Sparse& c : A.columns) columns.append(sparse_json(c));
    out["entries"] = columns;
    return out;
}

size_t json_size(const Json::Value& value, const char* what) {
    if (!value.isUInt64()) invalid(std::string(what) + " must be a nonnegative integer.");
    return value.asUInt64();
}

Matrix read_matrix(const Json::Value& value) {
    Matrix A;
    A.rows = json_size(value["rows"], "rows");
    A.cols = json_size(value["columns"], "columns");
    const Json::Value& entries = value["entries"];
    if (!entries.isArray() || entries.size() != A.cols) invalid("A sparse matrix lists one column per column.");
    check_dense(A.rows, A.cols);
    for (const auto& column : entries) A.columns.push_back(read_sparse(column, A.rows));
    return A;
}

Json::Value indices_json(const std::vector<size_t>& v) {
    Json::Value out(Json::arrayValue);
    for (size_t i : v) out.append(static_cast<Json::UInt64>(i));
    return out;
}

std::vector<size_t> read_indices(const Json::Value& value) {
    if (!value.isArray()) invalid("Expected an array of indices.");
    std::vector<size_t> out;
    for (const auto& item : value) out.push_back(json_size(item, "An index"));
    return out;
}

Json::Value rank_certificate(const Matrix& A, const RankData& data) {
    Json::Value c;
    c["kind"] = "matrix-rank";
    c["version"] = CERTIFICATE_VERSION;
    c["field"] = "QQ";
    c["claim"] = "The rank of the matrix over QQ is rank.";
    c["matrix"] = matrix_json(A);
    c["rank"] = static_cast<Json::UInt64>(data.rank);
    c["pivot_columns"] = indices_json(data.pivots);
    c["pivot_rows"] = indices_json(data.pivot_rows);
    Json::Value rows(Json::arrayValue);
    for (const Sparse& row : data.coefficients) rows.append(sparse_json(row));
    c["coefficients"] = rows;
    c["prime"] = std::to_string(data.prime);
    return c;
}

RankData read_rank_certificate(const Json::Value& c, const Matrix& A) {
    RankData data;
    data.rank = json_size(c["rank"], "rank");
    data.pivots = read_indices(c["pivot_columns"]);
    data.pivot_rows = read_indices(c["pivot_rows"]);
    const Json::Value& rows = c["coefficients"];
    if (!rows.isArray()) invalid("A rank certificate lists its coefficient rows.");
    for (const auto& row : rows) data.coefficients.push_back(read_sparse(row, A.cols));
    if (!c["prime"].isString() || !decimal(c["prime"].asString(), false) || c["prime"].asString().size() > 20)
        invalid("The certificate prime must be a decimal string.");
    data.prime = std::stoull(c["prime"].asString());
    return data;
}

// ---------------------------------------------------------------------------
// Cofactors of membership in the ideal of the partial derivatives, by a
// homogeneous Buchberger algorithm that records each element in terms of the
// generators. The certificates are checked by multiplying them out.

class Lift {
public:
    Lift(const Space& space, std::vector<QP> generators) : S_(space), generators_(std::move(generators)) {}

    void build() {
        for (size_t i = 0; i < generators_.size(); ++i) {
            if (generators_[i].zero()) continue;
            Element e{generators_[i], unit_cofactors(i), {}};
            insert(std::move(e));
        }
        size_t work = 0;
        while (!pairs_.empty()) {
            auto it = pairs_.begin();
            const auto [degree, i, j] = *it;
            (void)degree;
            pairs_.erase(it);
            tick(work);
            if (chain(i, j)) continue;
            Element s = spoly(i, j);
            top_reduce(s);
            if (!s.p.zero()) insert(std::move(s));
        }
    }

    // True with T = sum cofactors[i] * generators[i]; false when T is not in the ideal.
    bool represent(const QP& T, std::vector<QP>& cofactors) {
        std::vector<QP> quotients(G_.size(), QP(S_));
        QP h = T;
        size_t work = 0;
        while (!h.zero()) {
            tick(work);
            const Exp lead = h.exponent(0);
            const Q c = h.coefficient(0);
            size_t k = 0;
            while (k < G_.size() && !divides(G_[k].lead, lead)) ++k;
            if (k == G_.size()) return false;
            QP q = monomial(S_, shift(lead, G_[k].lead), c);
            h = h - q * G_[k].p;
            quotients[k] = quotients[k] + q;
        }
        cofactors.assign(generators_.size(), QP(S_));
        for (size_t k = 0; k < G_.size(); ++k) {
            if (quotients[k].zero()) continue;
            for (size_t i = 0; i < generators_.size(); ++i)
                if (!G_[k].cofactors[i].zero()) cofactors[i] = cofactors[i] + quotients[k] * G_[k].cofactors[i];
        }
        return true;
    }

private:
    struct Element {
        QP p;
        std::vector<QP> cofactors;
        Exp lead;
    };
    const Space& S_;
    std::vector<QP> generators_;
    std::vector<Element> G_;
    std::set<std::tuple<ulong, size_t, size_t>> pairs_;
    std::set<std::pair<size_t, size_t>> pending_;

    std::vector<QP> unit_cofactors(size_t i) const {
        std::vector<QP> c(generators_.size(), QP(S_));
        c[i] = constant(S_, Q(1));
        return c;
    }
    static Exp shift(const Exp& a, const Exp& b) {
        Exp r(a.size());
        for (size_t v = 0; v < a.size(); ++v) r[v] = a[v] - b[v];
        return r;
    }
    static Exp lcm(const Exp& a, const Exp& b) {
        Exp r(a.size());
        for (size_t v = 0; v < a.size(); ++v) r[v] = std::max(a[v], b[v]);
        return r;
    }
    void normalize(Element& e) {
        Q c = e.p.coefficient(0);
        fmpq_inv(c.v, c.v);
        e.p = scaled(e.p, c);
        for (QP& x : e.cofactors) x = scaled(x, c);
        e.lead = e.p.exponent(0);
    }
    void insert(Element&& e) {
        normalize(e);
        const size_t j = G_.size();
        G_.push_back(std::move(e));
        for (size_t i = 0; i < j; ++i) {
            bool coprime = true;
            for (size_t v = 0; v < G_[j].lead.size(); ++v)
                if (G_[i].lead[v] && G_[j].lead[v]) coprime = false;
            if (coprime) continue;  // Buchberger's product criterion
            pairs_.emplace(total(lcm(G_[i].lead, G_[j].lead)), i, j);
            pending_.emplace(i, j);
        }
    }
    bool is_pending(size_t a, size_t b) const { return pending_.count({std::min(a, b), std::max(a, b)}) > 0; }
    // Buchberger's chain criterion.
    bool chain(size_t i, size_t j) {
        pending_.erase({i, j});
        const Exp L = lcm(G_[i].lead, G_[j].lead);
        for (size_t k = 0; k < G_.size(); ++k)
            if (k != i && k != j && divides(G_[k].lead, L) && !is_pending(i, k) && !is_pending(j, k)) return true;
        return false;
    }
    Element spoly(size_t i, size_t j) const {
        const Exp L = lcm(G_[i].lead, G_[j].lead);
        const QP a = monomial(S_, shift(L, G_[i].lead), Q(1));
        const QP b = monomial(S_, shift(L, G_[j].lead), Q(1));
        Element s{a * G_[i].p - b * G_[j].p, std::vector<QP>(generators_.size(), QP(S_)), {}};
        for (size_t v = 0; v < generators_.size(); ++v)
            s.cofactors[v] = a * G_[i].cofactors[v] - b * G_[j].cofactors[v];
        return s;
    }
    void top_reduce(Element& h) {
        size_t work = 0;
        while (!h.p.zero()) {
            tick(work);
            const Exp lead = h.p.exponent(0);
            size_t k = 0;
            while (k < G_.size() && !divides(G_[k].lead, lead)) ++k;
            if (k == G_.size()) return;
            const QP q = monomial(S_, shift(lead, G_[k].lead), h.p.coefficient(0));
            h.p = h.p - q * G_[k].p;
            for (size_t v = 0; v < generators_.size(); ++v)
                if (!G_[k].cofactors[v].zero()) h.cofactors[v] = h.cofactors[v] - q * G_[k].cofactors[v];
        }
    }
};

std::vector<QP> gradient(const QP& F) {
    std::vector<QP> out;
    for (int v = 0; v < F.S->n; ++v) out.push_back(derivative(F, v));
    return out;
}

std::vector<std::vector<QP>> hessian_rows(const QP& F) {
    std::vector<std::vector<QP>> rows;
    for (int i = 0; i < F.S->n; ++i) {
        const QP Fi = derivative(F, i);
        std::vector<QP> row;
        for (int j = 0; j < F.S->n; ++j) row.push_back(derivative(Fi, j));
        rows.push_back(std::move(row));
    }
    return rows;
}

Json::Value rows_json(const std::vector<QP>& polys) {
    Json::Value out(Json::arrayValue);
    for (const QP& f : polys) out.append(write_row(f));
    return out;
}

std::vector<QP> read_rows(const Space& S, const Json::Value& value, const char* what) {
    if (!value.isArray()) invalid(std::string(what) + " must be an array of polynomial rows.");
    std::vector<QP> out;
    for (const auto& item : value) out.push_back(json_row(S, item, what));
    return out;
}

// Check a membership certificate: target = sum cofactors[i] * dF/dx_i.
std::string verify_membership(const QP& F, const QP& target, const std::vector<QP>& cofactors) {
    if (cofactors.size() != static_cast<size_t>(F.S->n)) return "A membership certificate needs one cofactor per coordinate.";
    QP sum(*F.S);
    for (int v = 0; v < F.S->n; ++v) sum = sum + cofactors[static_cast<size_t>(v)] * derivative(F, v);
    return equal(sum, target) ? "" : "The cofactors do not reproduce the target polynomial.";
}

// ---------------------------------------------------------------------------
// Algebraic cycle data shared by the context and the stateless verifier.

struct CycleData {
    std::vector<QP> equations, cofactors;
    std::vector<long> degrees;
    QP determinant;
    Q degree;
};

// Validate the decomposition F = sum f_i g_i and form det Jac(f_1, g_1, ...).
CycleData cycle_data(const QP& F, long d, const Json::Value& spec) {
    const Space& S = *F.S;
    const int N = S.n;
    if (N % 2) unsupported("Complete intersection cycle classes need an even dimensional hypersurface (an even number of coordinates).");
    const size_t pairs = static_cast<size_t>(N / 2);  // p + 1
    CycleData cycle{read_rows(S, spec["equations"], "equations"), read_rows(S, spec["cofactors"], "cofactors"),
                    {}, QP(S), Q(1)};
    if (cycle.equations.size() != pairs || cycle.cofactors.size() != pairs)
        invalid("A cycle in this hypersurface needs " + std::to_string(pairs) + " equations and " + std::to_string(pairs) +
                " cofactors.");
    QP sum(S);
    for (size_t i = 0; i < pairs; ++i) {
        const long a = homogeneous_degree(cycle.equations[i]);
        if (a < 1) invalid("Cycle equation " + std::to_string(i + 1) + " must be a nonconstant homogeneous polynomial.");
        if (a > d) invalid("Cycle equation " + std::to_string(i + 1) + " has degree above the degree of F.");
        const long b = homogeneous_degree(cycle.cofactors[i]);
        if (b == -2 || (b >= 0 && b != d - a))
            invalid("Cofactor " + std::to_string(i + 1) + " must be zero or homogeneous of degree " + std::to_string(d - a) +
                    " (the degree of F minus that of its equation).");
        cycle.degrees.push_back(a);
        fmpq_mul_si(cycle.degree.v, cycle.degree.v, a);
        sum = sum + cycle.equations[i] * cycle.cofactors[i];
    }
    if (!equal(sum, F)) invalid("The equations and cofactors do not satisfy F = f_1 g_1 + ... + f_{p+1} g_{p+1}.");
    std::vector<std::vector<QP>> rows;
    for (size_t i = 0; i < pairs; ++i) {
        rows.push_back(gradient(cycle.equations[i]));
        rows.push_back(gradient(cycle.cofactors[i]));
    }
    cycle.determinant = determinant_of(S, rows);
    return cycle;
}

long factorial(long p) {
    long r = 1;
    for (long k = 2; k <= p; ++k) r *= k;
    return r;
}

// ---------------------------------------------------------------------------
// The prepared Jacobian ring of one hypersurface.

struct Piece {
    long degree = 0;
    std::vector<Exp> monomials;  // decreasing grevlex order
    std::unordered_map<std::string, size_t> index;
};

std::string key(const Exp& e) {
    std::string k(e.size() * 2, '\0');
    for (size_t i = 0; i < e.size(); ++i) {
        k[2 * i] = static_cast<char>(e[i] & 0xff);
        k[2 * i + 1] = static_cast<char>((e[i] >> 8) & 0xff);
    }
    return k;
}

// a > b in grevlex for monomials of the same degree: compare the last coordinate first.
bool grevlex_greater(const Exp& a, const Exp& b) {
    for (size_t i = a.size(); i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i];
    return false;
}

struct ClassData {
    std::string kind;   // cycle, polarization or combination
    QP raw;             // sum of n_i det Jac(H_i)
    Q degree;           // degree of the cycle
    Json::Value spec;   // replayable definition
    Json::Value hypotheses;
};

struct Operator {
    long source = 0, target = 0;
    QP factor;
    Matrix matrix;
    std::unique_ptr<RankData> rank;
};

class Context {
public:
    std::mutex lock;
    std::unique_ptr<Space> space;
    int N = 0;
    long d = 0;
    QP F;
    std::vector<QP> grad;
    Basis basis;
    bool diagonal = false, smooth = false;
    std::vector<long> pure_power;
    long singular_dimension = -1;  // projective dimension of the singular locus
    double prepare_seconds = 0;
    std::map<long, Piece> pieces;
    std::vector<ClassData> classes;
    std::vector<std::unique_ptr<Operator>> operators;

    Context(const Json::Value& request) : space(make_space(request)), N(space->n), F(*space) {
        const auto start = std::chrono::steady_clock::now();
        F = json_row(*space, request["polynomial"], "polynomial");
        d = homogeneous_degree(F);
        if (d == -1) invalid("The zero polynomial does not define a hypersurface.");
        if (d == -2) invalid("A projective hypersurface needs a homogeneous equation.");
        if (d < 2) invalid("The Jacobian ring needs a hypersurface of degree at least two.");
        grad = gradient(F);
        // Euler's identity d F = sum x_i dF/dx_i, checked exactly.
        QP euler(*space);
        for (int v = 0; v < N; ++v) {
            QP x(*space);
            fmpq_mpoly_gen(x.p, v, space->ctx);
            euler = euler + x * grad[static_cast<size_t>(v)];
        }
        if (!equal(euler, scaled(F, Q(d)))) internal("Euler's identity failed for the computed derivatives.");
        diagonal = diagonal_form();
        if (diagonal) {
            // F = sum c_i x_i^d with every c_i nonzero: J = (x_0^{d-1}, ..., x_{N-1}^{d-1}).
            basis.R.init(N, 0);
            basis.monomial = true;
            for (int v = 0; v < N; ++v) {
                Exp e(static_cast<size_t>(N), 0);
                e[static_cast<size_t>(v)] = static_cast<ulong>(d - 1);
                basis.leads.push_back(e);
            }
            basis.numerator = numerator_of(basis.leads, N);
        } else {
            basis = groebner_basis(*space, grad);
        }
        pure_power.assign(static_cast<size_t>(N), -1);
        for (const Exp& e : basis.leads) {
            int support = -1, count = 0;
            for (int v = 0; v < N; ++v)
                if (e[static_cast<size_t>(v)]) { support = v; ++count; }
            if (count == 1) {
                long& best = pure_power[static_cast<size_t>(support)];
                const long k = static_cast<long>(e[static_cast<size_t>(support)]);
                if (best < 0 || k < best) best = k;
            }
        }
        smooth = std::all_of(pure_power.begin(), pure_power.end(), [](long k) { return k > 0; });
        long dimension;
        Z multiplicity;
        dimension_and_degree(basis.numerator, N, dimension, multiplicity);
        singular_dimension = dimension - 1;
        if (smooth != (dimension == 0)) internal("The leading ideal disagrees with the pure powers it contains.");
        if (smooth) {
            // A regular sequence of N forms of degree d-1: the numerator is (1 - t^{d-1})^N.
            std::vector<Z> expected(static_cast<size_t>(N * (d - 1) + 1));
            for (int k = 0; k <= N; ++k) {
                fmpz_bin_uiui(&expected[static_cast<size_t>(k * (d - 1))].v, static_cast<ulong>(N), static_cast<ulong>(k));
                if (k % 2) fmpz_neg(&expected[static_cast<size_t>(k * (d - 1))].v, &expected[static_cast<size_t>(k * (d - 1))].v);
            }
            std::vector<Z> got = basis.numerator;
            got.resize(expected.size());
            for (size_t i = 0; i < expected.size(); ++i)
                if (!fmpz_equal(&got[i].v, &expected[i].v) || basis.numerator.size() > expected.size())
                    internal("The Hilbert series of a finite Jacobian quotient is not that of a complete intersection.");
        }
        prepare_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    long socle() const { return N * (d - 2); }

    void require_smooth(const char* what) const {
        if (!smooth)
            unsupported(std::string(what) + " requires a smooth hypersurface; the Jacobian ideal of this one has a "
                        "zero locus of projective dimension " + std::to_string(singular_dimension) + ".");
    }

    // The dimension of the part of degree k of the Jacobian ring.
    std::string piece_dimension(long k) const {
        if (k < 0) return "0";
        Z value;
        hilbert_value(&value.v, basis.numerator, N, k);
        char* text = fmpz_get_str(nullptr, 10, &value.v);
        std::string out(text);
        flint_free(text);
        return out;
    }

    bool standard(const Exp& e) const {
        for (const Exp& lead : basis.leads)
            if (divides(lead, e)) return false;
        return true;
    }

    Piece& piece(long k) {
        auto found = pieces.find(k);
        if (found != pieces.end()) return found->second;
        Piece P;
        P.degree = k;
        if (k >= 0) {
            std::vector<long> bound(static_cast<size_t>(N));
            for (int v = 0; v < N; ++v)
                bound[static_cast<size_t>(v)] = pure_power[static_cast<size_t>(v)] > 0
                    ? std::min(k, pure_power[static_cast<size_t>(v)] - 1) : k;
            std::vector<long> suffix(static_cast<size_t>(N) + 1, 0);
            for (int v = N - 1; v >= 0; --v) suffix[static_cast<size_t>(v)] = suffix[static_cast<size_t>(v) + 1] + bound[static_cast<size_t>(v)];
            Exp e(static_cast<size_t>(N), 0);
            size_t visits = 0;
            enumerate(0, k, bound, suffix, e, P, visits);
            std::sort(P.monomials.begin(), P.monomials.end(), grevlex_greater);
            for (size_t i = 0; i < P.monomials.size(); ++i) P.index.emplace(key(P.monomials[i]), i);
        }
        if (std::to_string(P.monomials.size()) != piece_dimension(k))
            internal("The standard monomials of degree " + std::to_string(k) + " disagree with the Hilbert function.");
        return pieces.emplace(k, std::move(P)).first->second;
    }

    // Exact normal form modulo the Jacobian ideal.
    void normal_form(QP& f) {
        if (f.zero()) return;
        if (basis.monomial) {
            QP kept(*space);
            for (slong i = 0; i < f.length(); ++i) {
                const Exp e = f.exponent(i);
                if (standard(e)) fmpq_mpoly_push_term_fmpq_ui(kept.p, f.coefficient(i).v, e.data(), space->ctx);
            }
            canonical(kept);
            f = std::move(kept);
            return;
        }
        Z num, den;
        Poly P = to_engine(basis.R, f, num, den);
        basis.engine->reduce(P, 0, &num.v, &den.v);
        from_engine(basis.R, P, &num.v, &den.v, f);
    }

    // The coordinates of the normal form of f in the standard monomial basis of degree k.
    Sparse coordinates(const QP& f, long k) {
        QP r = f;
        normal_form(r);
        if (r.zero()) return {};
        Piece& P = piece(k);
        Sparse out;
        for (slong i = 0; i < r.length(); ++i) {
            const auto it = P.index.find(key(r.exponent(i)));
            if (it == P.index.end()) internal("A normal form left the standard monomials of its degree.");
            out.emplace_back(it->second, r.coefficient(i));
        }
        std::sort(out.begin(), out.end(), [](const Entry& x, const Entry& y) { return x.first < y.first; });
        return out;
    }

    // The degree of a homogeneous element, given explicitly for zero.
    long element_degree(const QP& f, const Json::Value& request) const {
        const long k = homogeneous_degree(f);
        if (k == -2) invalid("A class of the graded Jacobian ring needs a homogeneous polynomial.");
        if (request.isMember("degree")) {
            if (!request["degree"].isInt64()) invalid("degree must be an integer.");
            const long given = static_cast<long>(request["degree"].asInt64());
            if (k >= 0 && given != k) invalid("The polynomial does not have the requested degree.");
            return given;
        }
        if (k == -1) invalid("Give the degree of the zero element.");
        return k;
    }

    Json::Value hodge_type(long k) const {
        // (R_F)_k with k = (q+1)d - N is Gr_F^{n-q} of primitive middle cohomology.
        const long n = N - 2;
        if (!smooth || (k + N) % d) return Json::Value();
        const long q = (k + N) / d - 1;
        if (q < 0 || q > n) return Json::Value();
        Json::Value t(Json::arrayValue);
        t.append(static_cast<Json::Int64>(n - q));
        t.append(static_cast<Json::Int64>(q));
        return t;
    }

    Json::Value summary() const {
        Json::Value out;
        out["variables"] = N;
        out["degree"] = static_cast<Json::Int64>(d);
        out["dimension"] = N - 2;
        out["polynomial"] = write_row(F);
        out["gradient"] = rows_json(grad);
        out["smooth"] = smooth;
        out["diagonal"] = diagonal;
        out["monomial_ideal"] = basis.monomial;
        out["basis_size"] = static_cast<Json::UInt64>(basis.leads.size());
        out["basis_order"] = BASIS_ORDER;
        Json::Value numerator(Json::arrayValue);
        for (const Z& c : basis.numerator) {
            char* text = fmpz_get_str(nullptr, 10, &c.v);
            numerator.append(text);
            flint_free(text);
        }
        out["hilbert_numerator"] = numerator;
        Json::Value evidence;
        evidence["claim"] = "projective_hypersurface_smooth";
        evidence["value"] = smooth;
        evidence["evidence"] = "exact_computation";
        if (diagonal) {
            evidence["method"] = "F is diagonal with nonzero coefficients, so J is generated by the powers x_i^(d-1).";
        } else if (smooth) {
            evidence["method"] = "The reduced grevlex basis of the Jacobian ideal contains a pure power of every coordinate, "
                                 "so the ideal is primary to the irrelevant ideal and the partial derivatives have no common "
                                 "projective zero over the algebraic closure.";
        } else {
            evidence["method"] = "The leading ideal of the reduced grevlex basis of the Jacobian ideal has a Hilbert series "
                                 "of Krull dimension " + std::to_string(singular_dimension + 1) +
                                 ", so the partial derivatives vanish on a projective set of that dimension minus one.";
            evidence["singular_locus_dimension"] = static_cast<Json::Int64>(singular_dimension);
        }
        Json::Value powers(Json::arrayValue);
        for (long k : pure_power) powers.append(static_cast<Json::Int64>(k));
        evidence["pure_powers"] = powers;
        out["smoothness"] = evidence;
        out["prepare_seconds"] = prepare_seconds;
        if (smooth) {
            out["socle_degree"] = static_cast<Json::Int64>(socle());
            Z length;
            fmpz_set_si(&length.v, d - 1);
            fmpz_pow_ui(&length.v, &length.v, static_cast<ulong>(N));
            char* text = fmpz_get_str(nullptr, 10, &length.v);
            out["length"] = text;
            flint_free(text);
            Json::Value hodge(Json::arrayValue);
            for (long q = 0; q <= N - 2; ++q) {
                const long k = (q + 1) * d - N;
                Json::Value row;
                row["degree"] = static_cast<Json::Int64>(k);
                row["type"] = hodge_type(k);
                row["dimension"] = piece_dimension(k);
                hodge.append(row);
            }
            out["primitive_hodge_pieces"] = hodge;
        }
        if (N % 2 == 0) out["middle_degree"] = static_cast<Json::Int64>(middle_degree());
        out["coefficient_field"] = "QQ";
        return out;
    }

    // The determinant of the Hessian modulo J: c_H times the socle monomial.
    const Q& hessian_coefficient() {
        if (hessian_ready_) return hessian_coefficient_;
        require_smooth("The socle pairing");
        auto level = minors(*space, hessian_rows(F), static_cast<size_t>(N), static_cast<size_t>(N),
                            [this](QP& value) { normal_form(value); });
        const QP& H = level.begin()->second;
        Piece& top = piece(socle());
        if (top.monomials.size() != 1) internal("The socle of a smooth Jacobian ring is not one dimensional.");
        if (H.length() != 1 || top.monomials[0] != H.exponent(0))
            internal("The Hessian determinant does not span the socle of the Jacobian ring.");
        hessian_coefficient_ = H.coefficient(0);
        hessian_ready_ = true;
        return hessian_coefficient_;
    }

    // c with f = c det Hess(F) modulo J, for f of the socle degree.
    Q socle_coefficient(const QP& f) {
        QP r = f;
        normal_form(r);
        Q c;
        if (r.zero()) return c;
        if (r.length() != 1 || static_cast<long>(total(r.exponent(0))) != socle())
            invalid("The socle coefficient is defined for an element of the socle degree.");
        fmpq_div(c.v, r.coefficient(0).v, hessian_coefficient().v);
        return c;
    }

    Lift& lift() {
        if (!lift_) {
            require_smooth("A membership certificate");
            lift_ = std::make_unique<Lift>(*space, grad);
            lift_->build();
        }
        return *lift_;
    }

    Json::Value membership_certificate(const QP& target) {
        std::vector<QP> cofactors;
        if (!lift().represent(target, cofactors)) internal("A polynomial with zero normal form has no cofactors.");
        if (!verify_membership(F, target, cofactors).empty()) internal("Computed cofactors failed their own check.");
        Json::Value c;
        c["kind"] = "jacobian-membership";
        c["version"] = CERTIFICATE_VERSION;
        c["field"] = "QQ";
        c["claim"] = "target = sum_i cofactors[i] * dF/dx_i";
        c["variables"] = N;
        c["hypersurface"] = write_row(F);
        c["target"] = write_row(target);
        c["cofactors"] = rows_json(cofactors);
        return c;
    }

    QP hessian_determinant() const { return determinant_of(*space, hessian_rows(F)); }

    // Resolve a class specification, creating cycle and combination classes.
    size_t make_class(const Json::Value& spec) {
        if (!spec.isObject()) invalid("A class specification must be an object.");
        if (spec.isMember("id")) {
            const size_t id = json_size(spec["id"], "A class id");
            if (id >= classes.size()) invalid("Unknown class id.");
            return id;
        }
        require_smooth("A cycle class");
        if (N % 2) unsupported("Classes of middle dimensional cycles need an even dimensional hypersurface.");
        ClassData data{"", QP(*space), Q(), Json::Value(), Json::Value(Json::arrayValue)};
        if (spec.isMember("polarization")) {
            data.kind = "polarization";
            data.degree = Q(d);
            data.spec["polarization"] = true;
        } else if (spec.isMember("cycle")) {
            data.kind = "cycle";
            CycleData cycle = cycle_data(F, d, spec["cycle"]);
            check_complete_intersection(cycle, data.hypotheses);
            data.raw = std::move(cycle.determinant);
            data.degree = cycle.degree;
            Json::Value written;
            written["equations"] = rows_json(cycle.equations);
            written["cofactors"] = rows_json(cycle.cofactors);
            data.spec["cycle"] = written;
        } else if (spec.isMember("combination")) {
            data.kind = "combination";
            const Json::Value& terms = spec["combination"];
            if (!terms.isArray() || terms.empty()) invalid("A combination lists [coefficient, class] pairs.");
            Json::Value written(Json::arrayValue);
            for (const auto& term : terms) {
                if (!term.isArray() || term.size() != 2) invalid("A combination term is [coefficient, class].");
                const Q c = json_q(term[0]);
                const size_t id = make_class(term[1]);
                const ClassData& part = classes[id];
                data.raw = data.raw + scaled(part.raw, c);
                Q t;
                fmpq_mul(t.v, c.v, part.degree.v);
                fmpq_add(data.degree.v, data.degree.v, t.v);
                Json::Value item(Json::arrayValue);
                item.append(c.str());
                item.append(part.spec);
                written.append(item);
                for (const auto& h : part.hypotheses) data.hypotheses.append(h);
            }
            data.spec["combination"] = written;
        } else {
            invalid("A class specification gives id, cycle, polarization or combination.");
        }
        classes.push_back(std::move(data));
        return classes.size() - 1;
    }

    void check_complete_intersection(const CycleData& cycle, Json::Value& hypotheses) {
        const long p = N / 2 - 1;
        Basis I = groebner_basis(*space, cycle.equations);
        long dimension = -1;
        Z multiplicity;
        if (!I.unit) dimension_and_degree(I.numerator, N, dimension, multiplicity);
        if (dimension != p + 1)
            unsupported("The equations do not define a complete intersection of dimension " + std::to_string(p) +
                        " in projective space: their zero set has projective dimension " + std::to_string(dimension - 1) + ".");
        if (!fmpz_equal(&multiplicity.v, fmpq_numref(cycle.degree.v)))
            internal("The degree of a complete intersection differs from the product of its equation degrees.");
        Json::Value ci;
        ci["claim"] = "complete_intersection";
        ci["value"] = true;
        ci["codimension"] = static_cast<Json::Int64>(p + 1);
        ci["evidence"] = "exact_computation";
        ci["method"] = "The Hilbert series of the leading ideal of the reduced grevlex basis of (f_1, ..., f_{p+1}) has "
                       "Krull dimension p+1 and multiplicity the product of the equation degrees.";
        hypotheses.append(ci);
        // Generic reducedness by the Jacobian criterion; a complete intersection is then reduced.
        std::vector<std::vector<QP>> rows;
        for (const QP& f : cycle.equations) rows.push_back(gradient(f));
        auto level = minors(*space, rows, static_cast<size_t>(N), static_cast<size_t>(p + 1), [](QP&) {});
        std::vector<QP> generators = cycle.equations;
        for (auto& [mask, minor] : level)
            if (!minor.zero()) generators.push_back(std::move(minor));
        Basis singular = groebner_basis(*space, generators);
        long singular_dim = -1;
        Z unused;
        if (!singular.unit) dimension_and_degree(singular.numerator, N, singular_dim, unused);
        if (singular_dim >= p + 1)
            unsupported("The complete intersection is not reduced: its Jacobian matrix has rank below " +
                        std::to_string(p + 1) + " on a whole component. Theorem 1.1 is applied here only to "
                        "reduced complete intersections.");
        Json::Value reduced;
        reduced["claim"] = "reduced";
        reduced["value"] = true;
        reduced["evidence"] = "exact_computation";
        reduced["method"] = singular_dim < 1
            ? std::string("The maximal minors of the Jacobian matrix of the equations do not vanish anywhere on the "
                          "complete intersection, so it is smooth and reduced.")
            : "The maximal minors of the Jacobian matrix of the equations cut the complete intersection in "
              "projective dimension " + std::to_string(singular_dim - 1) + " < " + std::to_string(p) +
              ", so it is generically smooth and, being Cohen-Macaulay, reduced.";
        hypotheses.append(reduced);
        Json::Value decomposition;
        decomposition["claim"] = "decomposition";
        decomposition["value"] = true;
        decomposition["evidence"] = "exact_computation";
        decomposition["method"] = "Exact identity F = f_1 g_1 + ... + f_{p+1} g_{p+1}.";
        hypotheses.append(decomposition);
    }

    long middle_degree() const { return (N / 2) * (d - 2); }

    Json::Value class_json(size_t id, bool polynomials) {
        const ClassData& c = classes[id];
        const long p = N / 2 - 1;
        Json::Value out;
        out["class"] = static_cast<Json::UInt64>(id);
        out["kind"] = c.kind;
        out["spec"] = c.spec;
        out["degree"] = c.degree.str();
        Q ambient;
        divide_by(ambient, c.degree, d);
        out["ambient"] = ambient.str();
        out["codimension"] = static_cast<Json::Int64>(p);
        out["middle_degree"] = static_cast<Json::Int64>(middle_degree());
        const Sparse raw = coordinates(c.raw, middle_degree());
        out["determinant_coordinates"] = sparse_json(raw);
        Q factor(-factorial(p), static_cast<ulong>(d));
        Sparse primitive;
        for (const auto& [i, q] : raw) {
            Q t;
            fmpq_mul(t.v, q.v, factor.v);
            primitive.emplace_back(i, std::move(t));
        }
        out["primitive_coordinates"] = sparse_json(primitive);
        {
            QP reduced = c.raw;
            normal_form(reduced);
            out["primitive_representative"] = write_row(scaled(reduced, factor));
        }
        out["primitive_factor"] = factor.str();
        out["hodge_type"] = hodge_type(middle_degree());
        out["hypotheses"] = c.hypotheses;
        out["convention"] = CONVENTION;
        if (polynomials) {
            out["determinant"] = write_row(c.raw);
            QP reduced = c.raw;
            normal_form(reduced);
            out["determinant_normal_form"] = write_row(reduced);
        }
        return out;
    }

    // deg(a) deg(b)/d - c (d-1)^N / d with raw(a) raw(b) = c det Hess(F) mod J.
    Json::Value intersection(size_t a, size_t b, bool certify) {
        const ClassData& A = classes[a];
        const ClassData& B = classes[b];
        const QP product = A.raw * B.raw;
        const Q c = socle_coefficient(product);
        Q value, t;
        fmpq_mul(value.v, A.degree.v, B.degree.v);
        Z power;
        fmpz_set_si(&power.v, d - 1);
        fmpz_pow_ui(&power.v, &power.v, static_cast<ulong>(N));
        fmpq_mul_fmpz(t.v, c.v, &power.v);
        fmpq_sub(value.v, value.v, t.v);
        divide_by(value, value, d);
        Json::Value out;
        out["value"] = value.str();
        out["socle_coefficient"] = c.str();
        out["hessian_coefficient"] = hessian_coefficient().str();
        out["left_degree"] = A.degree.str();
        out["right_degree"] = B.degree.str();
        out["convention"] = CONVENTION;
        Json::Value hypotheses(Json::arrayValue);
        for (Json::Value h : A.hypotheses) {
            h["applies_to"] = "left";
            hypotheses.append(h);
        }
        for (Json::Value h : B.hypotheses) {
            h["applies_to"] = "right";
            hypotheses.append(h);
        }
        out["hypotheses"] = hypotheses;
        out["evidence"] = "exact_computation";
        if (certify) {
            const QP target = product - scaled(hessian_determinant(), c);
            Json::Value cert;
            cert["kind"] = "intersection-number";
            cert["version"] = CERTIFICATE_VERSION;
            cert["field"] = "QQ";
            cert["convention"] = CONVENTION;
            cert["claim"] = "left . right = (deg left deg right - c (d-1)^N)/d with raw(left) raw(right) - c det Hess(F) in J";
            cert["variables"] = N;
            cert["hypersurface"] = write_row(F);
            cert["left"] = A.spec;
            cert["right"] = B.spec;
            cert["socle_coefficient"] = c.str();
            cert["value"] = value.str();
            cert["cofactors"] = membership_certificate(target)["cofactors"];
            cert["hypotheses"] = hypotheses;
            out["certificate"] = cert;
            out["evidence"] = "exact_certificate_verified";
        }
        return out;
    }

    Json::Value relations(const std::vector<size_t>& ids, bool certify) {
        // Column j: the degree of class j (its ambient part times d) and the
        // coordinates of its raw determinant class in the middle degree.
        const long e = middle_degree();
        Matrix A;
        A.rows = 1 + piece(e).monomials.size();
        A.cols = ids.size();
        for (size_t id : ids) {
            Sparse column;
            if (!classes[id].degree.zero()) column.emplace_back(0, classes[id].degree);
            for (auto& [i, q] : coordinates(classes[id].raw, e)) column.emplace_back(i + 1, std::move(q));
            A.columns.push_back(std::move(column));
        }
        const RankData data = analyze(A);
        const std::vector<Sparse> kernel = kernel_of(A, data);
        if (!verify_kernel(A, data, kernel).empty()) internal("A computed relation certificate failed its check.");
        Json::Value out;
        out["rank"] = static_cast<Json::UInt64>(data.rank);
        Json::Value rel(Json::arrayValue);
        for (const Sparse& v : kernel) {
            Json::Value dense(Json::arrayValue);
            std::vector<Q> values(ids.size());
            for (const auto& [j, q] : v) values[j] = q;
            for (const Q& q : values) dense.append(q.str());
            rel.append(dense);
        }
        out["relations"] = rel;
        out["evidence"] = "exact_certificate_verified";
        out["convention"] = CONVENTION;
        Json::Value specs(Json::arrayValue);
        Json::Value hypotheses(Json::arrayValue);
        for (size_t j = 0; j < ids.size(); ++j) {
            specs.append(classes[ids[j]].spec);
            for (Json::Value h : classes[ids[j]].hypotheses) {
                h["applies_to"] = static_cast<Json::UInt64>(j);
                hypotheses.append(h);
            }
        }
        out["hypotheses"] = hypotheses;
        Json::Value kernel_certificate;
        kernel_certificate["kind"] = "matrix-kernel";
        kernel_certificate["version"] = CERTIFICATE_VERSION;
        kernel_certificate["rank_certificate"] = rank_certificate(A, data);
        Json::Value vectors(Json::arrayValue);
        for (const Sparse& v : kernel) vectors.append(sparse_json(v));
        kernel_certificate["kernel"] = vectors;
        out["kernel_certificate"] = kernel_certificate;
        if (certify) {
            Json::Value list(Json::arrayValue);
            for (const Sparse& v : kernel) {
                QP sum(*space);
                Json::Value coefficients(Json::arrayValue);
                std::vector<Q> values(ids.size());
                for (const auto& [j, q] : v) values[j] = q;
                for (size_t j = 0; j < ids.size(); ++j) {
                    sum = sum + scaled(classes[ids[j]].raw, values[j]);
                    coefficients.append(values[j].str());
                }
                Json::Value cert;
                cert["kind"] = "class-relation";
                cert["version"] = CERTIFICATE_VERSION;
                cert["field"] = "QQ";
                cert["convention"] = CONVENTION;
                cert["claim"] = "sum_j coefficients[j] [classes[j]] = 0 in H^{2p}(X, QQ)";
                cert["variables"] = N;
                cert["hypersurface"] = write_row(F);
                cert["classes"] = specs;
                cert["coefficients"] = coefficients;
                cert["cofactors"] = membership_certificate(sum)["cofactors"];
                cert["hypotheses"] = hypotheses;
                list.append(cert);
            }
            out["relation_certificates"] = list;
        }
        return out;
    }

    Operator& multiplication(const QP& factor, long source) {
        const long e = homogeneous_degree(factor);
        if (e == -2) invalid("A multiplication map needs a homogeneous multiplier.");
        auto op = std::make_unique<Operator>(Operator{source, source + std::max(e, 0L), factor, {}, nullptr});
        if (e == -1) {
            // The zero multiplier: give its target degree explicitly as the source degree.
            op->target = source;
        }
        normal_form(op->factor);
        Piece& from = piece(source);
        Piece& to = piece(op->target);
        op->matrix.rows = to.monomials.size();
        op->matrix.cols = from.monomials.size();
        size_t work = 0;
        if (basis.monomial) {
            const slong terms = op->factor.length();
            std::vector<Exp> exps;
            std::vector<Q> coefficients;
            for (slong i = 0; i < terms; ++i) {
                exps.push_back(op->factor.exponent(i));
                coefficients.push_back(op->factor.coefficient(i));
            }
            Exp product(static_cast<size_t>(N));
            for (const Exp& m : from.monomials) {
                tick(work);
                std::map<size_t, Q> column;
                for (size_t t = 0; t < exps.size(); ++t) {
                    for (int v = 0; v < N; ++v) product[static_cast<size_t>(v)] = m[static_cast<size_t>(v)] + exps[t][static_cast<size_t>(v)];
                    if (!standard(product)) continue;
                    const size_t row = to.index.at(key(product));
                    fmpq_add(column[row].v, column[row].v, coefficients[t].v);
                }
                Sparse sparse;
                for (auto& [i, q] : column)
                    if (!q.zero()) sparse.emplace_back(i, std::move(q));
                op->matrix.columns.push_back(std::move(sparse));
            }
        } else {
            for (const Exp& m : from.monomials) {
                tick(work);
                const QP product = monomial(*space, m, Q(1)) * op->factor;
                op->matrix.columns.push_back(coordinates(product, op->target));
            }
        }
        operators.push_back(std::move(op));
        return *operators.back();
    }

private:
    bool hessian_ready_ = false;
    Q hessian_coefficient_;
    std::unique_ptr<Lift> lift_;

    static std::unique_ptr<Space> make_space(const Json::Value& request) {
        if (!request.isObject()) invalid("A Jacobian ring request must be an object.");
        if (!request["variables"].isInt()) invalid("variables must be the number of coordinates.");
        const int n = request["variables"].asInt();
        if (n < 2) invalid("A projective hypersurface needs at least two coordinates.");
        if (n > MAX_VARIABLES) throw Limit("Unsupported number of variables.");
        return std::make_unique<Space>(n);
    }

    bool diagonal_form() const {
        if (F.length() != N) return false;
        std::vector<bool> seen(static_cast<size_t>(N), false);
        for (slong i = 0; i < F.length(); ++i) {
            const Exp e = F.exponent(i);
            int support = -1;
            for (int v = 0; v < N; ++v)
                if (e[static_cast<size_t>(v)]) {
                    if (support >= 0) return false;
                    support = v;
                }
            if (support < 0 || seen[static_cast<size_t>(support)]) return false;
            seen[static_cast<size_t>(support)] = true;
        }
        return true;
    }

    void enumerate(int v, long remaining, const std::vector<long>& bound, const std::vector<long>& suffix, Exp& e,
                   Piece& P, size_t& visits) {
        if (remaining > suffix[static_cast<size_t>(v)]) return;
        if (v == N - 1) {
            if (remaining > bound[static_cast<size_t>(v)]) return;
            e[static_cast<size_t>(v)] = static_cast<ulong>(remaining);
            if (++visits > MONOMIAL_VISIT_LIMIT) throw Limit("Listing this graded piece exceeds the monomial limit.");
            if ((visits & 0xffff) == 0) check_deadline();
            if (standard(e)) P.monomials.push_back(e);
            return;
        }
        const long top = std::min(remaining, bound[static_cast<size_t>(v)]);
        for (long k = top; k >= 0; --k) {
            e[static_cast<size_t>(v)] = static_cast<ulong>(k);
            enumerate(v + 1, remaining - k, bound, suffix, e, P, visits);
        }
        e[static_cast<size_t>(v)] = 0;
    }
};

// ---------------------------------------------------------------------------
// Requests.

Json::Value piece_json(Context& C, const Json::Value& request) {
    if (!request["degree"].isInt64()) invalid("degree must be an integer.");
    const long k = static_cast<long>(request["degree"].asInt64());
    Json::Value out;
    out["degree"] = static_cast<Json::Int64>(k);
    out["dimension"] = C.piece_dimension(k);
    out["hodge_type"] = C.hodge_type(k);
    out["basis_order"] = BASIS_ORDER;
    if (request.get("basis", false).asBool()) {
        const size_t limit = request.isMember("limit") ? json_size(request["limit"], "limit") : 100000;
        const std::string dimension = out["dimension"].asString();
        if (dimension.size() > 18 || std::stoull(dimension) > limit)
            throw Limit("The basis of degree " + std::to_string(k) + " has " + dimension +
                        " elements, above the listing limit " + std::to_string(limit) + ".");
        Json::Value rows(Json::arrayValue);
        for (const Exp& e : C.piece(k).monomials) rows.append(monomial_row(e));
        out["basis"] = rows;
    }
    return out;
}

Json::Value element_json(Context& C, const Json::Value& request) {
    QP f = constant(*C.space, Q(1));
    Json::Value degree_request = request;
    if (request.isMember("factors")) {
        const std::vector<QP> factors = read_rows(*C.space, request["factors"], "factors");
        if (factors.empty()) invalid("Give at least one factor.");
        const Json::Value& degrees = request["factor_degrees"];
        if (!degrees.isNull() && (!degrees.isArray() || degrees.size() != factors.size()))
            invalid("factor_degrees lists one degree per factor.");
        long total_degree = 0;
        for (size_t i = 0; i < factors.size(); ++i) {
            long k = homogeneous_degree(factors[i]);
            if (k == -2) invalid("Each factor must be homogeneous.");
            if (!degrees.isNull()) {
                if (!degrees[static_cast<Json::ArrayIndex>(i)].isInt64()) invalid("factor_degrees must be integers.");
                const long given = static_cast<long>(degrees[static_cast<Json::ArrayIndex>(i)].asInt64());
                if (k >= 0 && k != given) invalid("A factor does not have its stated degree.");
                k = given;
            } else if (k == -1) {
                invalid("Give factor_degrees when a factor is zero.");
            }
            total_degree += k;
        }
        if (!request.isMember("degree")) degree_request["degree"] = static_cast<Json::Int64>(total_degree);
        // Reduce each factor first: the product of normal forms has the same class.
        f = factors[0];
        C.normal_form(f);
        for (size_t i = 1; i < factors.size(); ++i) {
            QP g = factors[i];
            C.normal_form(g);
            f = f * g;
        }
    } else if (request.isMember("combination")) {
        // sum_i c_i P_i for classes P_i of one degree.
        const Json::Value& terms = request["combination"];
        if (!terms.isArray() || terms.empty()) invalid("A combination lists [coefficient, polynomial] pairs.");
        f = QP(*C.space);
        for (const auto& term : terms) {
            if (!term.isArray() || term.size() != 2) invalid("A combination term is [coefficient, polynomial].");
            f = f + scaled(json_row(*C.space, term[1], "polynomial"), json_q(term[0]));
        }
    } else {
        f = json_row(*C.space, request["polynomial"], "polynomial");
    }
    const long k = C.element_degree(f, degree_request);
    const Sparse coordinates = C.coordinates(f, k);
    QP representative = f;
    C.normal_form(representative);
    Json::Value out;
    out["degree"] = static_cast<Json::Int64>(k);
    out["dimension"] = C.piece_dimension(k);
    out["coordinates"] = sparse_json(coordinates);
    out["representative"] = write_row(representative);
    out["zero"] = representative.zero();
    out["hodge_type"] = C.hodge_type(k);
    if (C.smooth && k == C.socle()) out["socle_coefficient"] = C.socle_coefficient(representative).str();
    if (request.get("certificate", false).asBool() && representative.zero())
        out["certificate"] = C.membership_certificate(f);
    return out;
}

Json::Value operator_json(Context& C, size_t id, const Operator& op) {
    Json::Value out;
    out["operator"] = static_cast<Json::UInt64>(id);
    out["source_degree"] = static_cast<Json::Int64>(op.source);
    out["target_degree"] = static_cast<Json::Int64>(op.target);
    out["rows"] = static_cast<Json::UInt64>(op.matrix.rows);
    out["columns"] = static_cast<Json::UInt64>(op.matrix.cols);
    size_t nonzeros = 0;
    for (const Sparse& c : op.matrix.columns) nonzeros += c.size();
    out["nonzeros"] = static_cast<Json::UInt64>(nonzeros);
    out["multiplier"] = write_row(op.factor);
    out["source_type"] = C.hodge_type(op.source);
    out["target_type"] = C.hodge_type(op.target);
    return out;
}

Operator& operator_at(Context& C, const Json::Value& request) {
    const size_t id = json_size(request["operator"], "operator");
    if (id >= C.operators.size()) invalid("Unknown operator.");
    return *C.operators[id];
}

// The polynomial sum_i v_i m_i for the standard monomials m_i of a piece.
std::string combination_row(const Space& S, const Piece& P, const Sparse& v) {
    QP f(S);
    for (const auto& [i, q] : v) fmpq_mpoly_push_term_fmpq_ui(f.p, q.v, P.monomials[i].data(), S.ctx);
    canonical(f);
    return write_row(f);
}

Json::Value rank_json(Context& C, Operator& op, bool kernel, bool certificate) {
    if (!op.rank) {
        op.rank = std::make_unique<RankData>(analyze(op.matrix, false));
        if (!verify_rank(op.matrix, *op.rank).empty()) internal("A computed rank certificate failed its check.");
    }
    if (kernel && op.rank->coefficients.size() != op.rank->rank) {
        // The kernel needs the exact echelon form.
        op.rank = std::make_unique<RankData>(analyze(op.matrix, true));
        if (!verify_rank(op.matrix, *op.rank).empty()) internal("A computed rank certificate failed its check.");
    }
    Json::Value out;
    out["rank"] = static_cast<Json::UInt64>(op.rank->rank);
    out["nullity"] = static_cast<Json::UInt64>(op.matrix.cols - op.rank->rank);
    out["evidence"] = "exact_certificate_verified";
    out["pivot_columns"] = indices_json(op.rank->pivots);
    if (kernel) {
        const std::vector<Sparse> K = kernel_of(op.matrix, *op.rank);
        if (!verify_kernel(op.matrix, *op.rank, K).empty()) internal("A computed kernel failed its check.");
        Json::Value vectors(Json::arrayValue), representatives(Json::arrayValue);
        const Piece& source = C.piece(op.source);
        for (const Sparse& v : K) {
            vectors.append(sparse_json(v));
            representatives.append(combination_row(*C.space, source, v));
        }
        out["kernel"] = vectors;
        out["kernel_representatives"] = representatives;
        if (certificate) {
            Json::Value c;
            c["kind"] = "matrix-kernel";
            c["version"] = CERTIFICATE_VERSION;
            c["rank_certificate"] = rank_certificate(op.matrix, *op.rank);
            c["kernel"] = vectors;
            out["certificate"] = c;
        }
    } else if (certificate) {
        out["certificate"] = rank_certificate(op.matrix, *op.rank);
    }
    return out;
}

Json::Value call(Context& C, const Json::Value& request) {
    const std::string action = request.get("action", "").asString();
    if (action == "summary") return C.summary();
    if (action == "piece") return piece_json(C, request);
    if (action == "element") return element_json(C, request);
    if (action == "basis") {
        Json::Value rows(Json::arrayValue);
        if (C.basis.engine) {
            QP g(*C.space);
            Z one;
            fmpz_one(&one.v);
            for (const Element& e : C.basis.engine->G) {
                from_engine(C.basis.R, e.p, &one.v, &e.p.c[0].v, g);
                rows.append(write_row(g));
            }
        } else {
            for (const Exp& e : C.basis.leads) rows.append(monomial_row(e));
        }
        return rows;
    }
    if (action == "multiplication") {
        const QP factor = json_row(*C.space, request["polynomial"], "polynomial");
        if (!request["source_degree"].isInt64()) invalid("source_degree must be an integer.");
        Operator& op = C.multiplication(factor, static_cast<long>(request["source_degree"].asInt64()));
        return operator_json(C, C.operators.size() - 1, op);
    }
    if (action == "operator_rank") {
        Operator& op = operator_at(C, request);
        return rank_json(C, op, request.get("kernel", false).asBool(), request.get("certificate", false).asBool());
    }
    if (action == "operator_matrix") {
        Operator& op = operator_at(C, request);
        const size_t limit = request.isMember("limit") ? json_size(request["limit"], "limit") : 1000000;
        size_t nonzeros = 0;
        for (const Sparse& c : op.matrix.columns) nonzeros += c.size();
        if (nonzeros > limit) throw Limit("The matrix has " + std::to_string(nonzeros) +
                                          " nonzero entries, above the export limit " + std::to_string(limit) + ".");
        return matrix_json(op.matrix);
    }
    if (action == "class") {
        const size_t id = C.make_class(request["spec"]);
        return C.class_json(id, request.get("polynomials", true).asBool());
    }
    if (action == "intersection") {
        const size_t a = C.make_class(request["left"]);
        const size_t b = C.make_class(request["right"]);
        return C.intersection(a, b, request.get("certificate", false).asBool());
    }
    if (action == "relations") {
        const Json::Value& list = request["classes"];
        if (!list.isArray() || list.empty()) invalid("relations needs a nonempty list of classes.");
        std::vector<size_t> ids;
        for (const auto& spec : list) ids.push_back(C.make_class(spec));
        return C.relations(ids, request.get("certificate", false).asBool());
    }
    if (action == "hessian") {
        Json::Value out;
        out["coefficient"] = C.hessian_coefficient().str();
        out["socle_degree"] = static_cast<Json::Int64>(C.socle());
        out["socle_monomial"] = monomial_row(C.piece(C.socle()).monomials.at(0));
        if (request.get("polynomial", false).asBool()) out["determinant"] = write_row(C.hessian_determinant());
        return out;
    }
    invalid("Unknown Jacobian ring action " + action + ".");
}

// ---------------------------------------------------------------------------
// Stateless verification of certificates.

QP class_raw(const QP& F, long d, const Json::Value& spec, Q& degree) {
    const Space& S = *F.S;
    if (!spec.isObject()) invalid("A class specification must be an object.");
    if (spec.isMember("polarization")) {
        degree = Q(d);
        return QP(S);
    }
    if (spec.isMember("cycle")) {
        CycleData cycle = cycle_data(F, d, spec["cycle"]);
        degree = cycle.degree;
        return std::move(cycle.determinant);
    }
    if (spec.isMember("combination")) {
        QP raw(S);
        degree = Q();
        for (const auto& term : spec["combination"]) {
            if (!term.isArray() || term.size() != 2) invalid("A combination term is [coefficient, class].");
            const Q c = json_q(term[0]);
            Q part;
            raw = raw + scaled(class_raw(F, d, term[1], part), c);
            fmpq_mul(part.v, part.v, c.v);
            fmpq_add(degree.v, degree.v, part.v);
        }
        return raw;
    }
    invalid("A certificate class must be written out as a cycle, polarization or combination.");
}

std::string check_certificate(const Json::Value& c);

// A certificate that is malformed or whose data contradict its claim is invalid;
// the reply says why instead of failing the request.
Json::Value verify(const Json::Value& c) {
    std::string reason;
    try {
        if (!c.isObject()) invalid("A certificate must be an object.");
        reason = check_certificate(c);
    } catch (const Failure& f) {
        if (f.code != "invalid_input" && f.code != "unsupported") throw;
        reason = f.what();
    }
    Json::Value out;
    out["valid"] = reason.empty();
    out["kind"] = c.isObject() ? c.get("kind", "").asString() : "";
    if (!reason.empty()) out["reason"] = reason;
    return out;
}

std::string check_certificate(const Json::Value& c) {
    const std::string kind = c.get("kind", "").asString();
    std::string reason;
    if (c.get("version", 0).asInt() != CERTIFICATE_VERSION) {
        reason = "Unsupported certificate version.";
    } else if (kind == "matrix-rank") {
        const Matrix A = read_matrix(c["matrix"]);
        reason = verify_rank(A, read_rank_certificate(c, A));
    } else if (kind == "matrix-kernel") {
        const Json::Value& rc = c["rank_certificate"];
        const Matrix A = read_matrix(rc["matrix"]);
        std::vector<Sparse> K;
        if (!c["kernel"].isArray()) invalid("A kernel certificate lists its vectors.");
        for (const auto& v : c["kernel"]) K.push_back(read_sparse(v, A.cols));
        reason = verify_kernel(A, read_rank_certificate(rc, A), K);
    } else if (kind == "jacobian-membership" || kind == "intersection-number" || kind == "class-relation") {
        if (!c["variables"].isInt() || c["variables"].asInt() < 2 || c["variables"].asInt() > MAX_VARIABLES)
            invalid("The certificate gives the number of coordinates.");
        Space S(c["variables"].asInt());
        const QP F = json_row(S, c["hypersurface"], "hypersurface");
        const long d = homogeneous_degree(F);
        if (d < 2) invalid("The certificate hypersurface must be homogeneous of degree at least two.");
        const std::vector<QP> cofactors = read_rows(S, c["cofactors"], "cofactors");
        if (kind == "jacobian-membership") {
            reason = verify_membership(F, json_row(S, c["target"], "target"), cofactors);
        } else if (kind == "intersection-number") {
            if (c.get("convention", "").asString() != CONVENTION) {
                reason = "The certificate uses a different class convention.";
            } else {
                Q da, db;
                const QP a = class_raw(F, d, c["left"], da);
                const QP b = class_raw(F, d, c["right"], db);
                const Q cH = json_q(c["socle_coefficient"]);
                const QP target = a * b - scaled(determinant_of(S, hessian_rows(F)), cH);
                reason = verify_membership(F, target, cofactors);
                if (reason.empty()) {
                    Q value, t;
                    fmpq_mul(value.v, da.v, db.v);
                    Z power;
                    fmpz_set_si(&power.v, d - 1);
                    fmpz_pow_ui(&power.v, &power.v, static_cast<ulong>(S.n));
                    fmpq_mul_fmpz(t.v, cH.v, &power.v);
                    fmpq_sub(value.v, value.v, t.v);
                    Z dz;
                    fmpz_set_si(&dz.v, d);
                    fmpq_div_fmpz(value.v, value.v, &dz.v);
                    if (!fmpq_equal(value.v, json_q(c["value"]).v)) reason = "The stated value does not follow from the socle coefficient.";
                }
            }
        } else {
            if (c.get("convention", "").asString() != CONVENTION) {
                reason = "The certificate uses a different class convention.";
            } else {
                const Json::Value& specs = c["classes"];
                const Json::Value& coefficients = c["coefficients"];
                if (!specs.isArray() || !coefficients.isArray() || specs.size() != coefficients.size())
                    invalid("A relation certificate lists one coefficient per class.");
                QP sum(S);
                Q degree;
                for (Json::ArrayIndex j = 0; j < specs.size(); ++j) {
                    Q part;
                    const Q cj = json_q(coefficients[j]);
                    sum = sum + scaled(class_raw(F, d, specs[j], part), cj);
                    fmpq_mul(part.v, part.v, cj.v);
                    fmpq_add(degree.v, degree.v, part.v);
                }
                if (!degree.zero()) reason = "The combination has nonzero degree, so its ambient part does not vanish.";
                else reason = verify_membership(F, sum, cofactors);
            }
        }
    } else {
        reason = "Unknown certificate kind.";
    }
    return reason;
}

// ---------------------------------------------------------------------------
// The C interface. Replies are JSON {"result": ...} or {"error": {code, message}}.

thread_local std::string reply_text;
thread_local std::string error_text;

Json::Value parse(const char* input) {
    Json::Value request;
    Json::CharReaderBuilder reader;
    std::istringstream stream(input ? input : "");
    std::string error;
    if (!Json::parseFromStream(reader, stream, &request, &error)) invalid("Invalid JSON request: " + error);
    return request;
}

std::string text(const Json::Value& value) {
    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    return Json::writeString(writer, value);
}

Json::Value error_json(const std::string& code, const std::string& message) {
    Json::Value e;
    e["error"]["code"] = code;
    e["error"]["message"] = message;
    return e;
}

template<class Work>
Json::Value guarded(const Json::Value& request, Work&& work) {
    try {
        std::unique_ptr<DeadlineScope> scope;
        if (request.isObject() && request.isMember("seconds")) {
            if (!request["seconds"].isNumeric() || request["seconds"].asDouble() <= 0)
                invalid("seconds must be a positive number.");
            const auto at = std::chrono::steady_clock::now() +
                            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(request["seconds"].asDouble()));
            scope = std::make_unique<DeadlineScope>(at);
        }
        Json::Value out;
        out["result"] = work();
        return out;
    } catch (const Failure& f) {
        return error_json(f.code, f.what());
    } catch (const Expired& e) {
        return error_json("resource_exhausted", e.what());
    } catch (const Limit& e) {
        return error_json("resource_exhausted", e.what());
    } catch (const Swell&) {
        return error_json("resource_exhausted", "The exact computation exceeded its coefficient limits.");
    } catch (const std::bad_alloc&) {
        return error_json("resource_exhausted", "The computation ran out of memory.");
    } catch (const std::invalid_argument& e) {
        return error_json("invalid_input", e.what());
    } catch (const std::exception& e) {
        return error_json("internal_error", e.what());
    } catch (...) {
        return error_json("internal_error", "Unknown failure.");
    }
}

}  // namespace
}  // namespace atlas::jacobian

using namespace atlas::jacobian;

extern "C" {

// Prepare a context from {"variables": N, "polynomial": row, "seconds"?}.
// Returns null with atlas_jacobian_error() describing the failure.
void* atlas_jacobian_open(const char* input) noexcept {
    Context* context = nullptr;
    Json::Value request;
    const Json::Value reply = guarded(Json::Value(), [&]() -> Json::Value {
        request = parse(input);
        return Json::Value();
    });
    if (reply.isMember("error")) {
        error_text = text(reply);
        return nullptr;
    }
    const Json::Value made = guarded(request, [&]() -> Json::Value {
        context = new Context(request);
        return Json::Value();
    });
    if (made.isMember("error")) {
        error_text = text(made);
        return nullptr;
    }
    return context;
}

const char* atlas_jacobian_error() noexcept { return error_text.c_str(); }

// One action on a prepared context; the reply stays valid until the next call on this thread.
const char* atlas_jacobian_call(void* handle, const char* input) noexcept {
    Context* context = static_cast<Context*>(handle);
    Json::Value request;
    Json::Value reply = guarded(Json::Value(), [&]() -> Json::Value {
        request = parse(input);
        return Json::Value();
    });
    if (!reply.isMember("error")) {
        std::lock_guard<std::mutex> hold(context->lock);
        reply = guarded(request, [&]() { return call(*context, request); });
    }
    reply_text = text(reply);
    return reply_text.c_str();
}

void atlas_jacobian_close(void* handle) noexcept { delete static_cast<Context*>(handle); }

// A whole experiment in one call: {"variables", "polynomial", "steps": [actions], "seconds"?}.
// The context is prepared once and every step reuses it; the reply lists the
// summary and one result or error per step.
const char* atlas_jacobian_experiment(const char* input) noexcept {
    Json::Value request;
    Json::Value reply = guarded(Json::Value(), [&]() -> Json::Value {
        request = parse(input);
        return Json::Value();
    });
    if (!reply.isMember("error")) {
        reply = guarded(request, [&]() -> Json::Value {
            Context context(request);
            Json::Value out;
            out["summary"] = context.summary();
            Json::Value results(Json::arrayValue);
            const Json::Value& steps = request["steps"];
            if (!steps.isNull() && !steps.isArray()) invalid("steps must be an array of actions.");
            for (const auto& step : steps) {
                const Json::Value one = guarded(Json::Value(), [&]() { return call(context, step); });
                results.append(one);
                // Only the time budget stops the remaining steps; a size limit ends one step.
                if (one.isMember("error") && one["error"]["message"].asString() == atlas::Expired().what()) break;
            }
            out["steps"] = results;
            return out;
        });
    }
    reply_text = text(reply);
    return reply_text.c_str();
}

// Check a certificate without the context that produced it.
const char* atlas_jacobian_verify(const char* input) noexcept {
    Json::Value request;
    Json::Value reply = guarded(Json::Value(), [&]() -> Json::Value {
        request = parse(input);
        return Json::Value();
    });
    if (!reply.isMember("error")) reply = guarded(request, [&]() { return verify(request["certificate"]); });
    reply_text = text(reply);
    return reply_text.c_str();
}

}
