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
#include "handle_registry.hpp"
#include "monomial_index.hpp"
#include <flint/ulong_extras.h>
#include <json/json.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <pthread.h>

namespace atlas::jacobian {
namespace {

// Theorem 1.1 and Corollary 8.1(ii) of R. Villaflor Loyola, "Periods of
// complete intersection algebraic cycles", Manuscripta Math. (2021),
// arXiv:1812.03964v5, with the row order H = (f_1, g_1, ..., f_{p+1}, g_{p+1}).
constexpr const char* CONVENTION = "villaflor-ci-v1";
constexpr const char* BASIS_ORDER = "grevlex-standard-monomials-decreasing";
constexpr int CERTIFICATE_VERSION = 1;
constexpr size_t DENSE_ENTRY_LIMIT = 16000000;   // entries of one dense matrix
constexpr size_t MONOMIAL_VISIT_LIMIT = 50000000;  // exponent vectors visited to list one graded piece
// Estimated bytes of the dense matrices that one step keeps at once, at one
// machine word per entry: four matrices at the dense entry limit.
constexpr size_t DENSE_BYTE_LIMIT = 4 * DENSE_ENTRY_LIMIT * sizeof(ulong);
constexpr size_t SPARSE_NONZERO_LIMIT = 16000000;  // nonzeros of one sparse matrix export
constexpr size_t SPARSE_EXPORT_DEFAULT = 1000000;  // the export limit when a request gives none
constexpr size_t DENSE_EXPORT_LIMIT = 16000000;    // entries of one dense presentation of a sparse matrix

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
// Resource budgets, cooperative deadlines and test-only fault injection.
//
// The budgets are process wide. Only atlas_jacobian_testing, which does
// nothing unless ATLAS_JACOBIAN_TESTING=1 is set in the environment, can
// lower them or arm a fault. Ordinary requests only read them.

struct Budgets {
    std::atomic<size_t> dense_entries{DENSE_ENTRY_LIMIT};
    std::atomic<size_t> dense_bytes{DENSE_BYTE_LIMIT};
    std::atomic<size_t> sparse_nonzeros{SPARSE_NONZERO_LIMIT};
    std::atomic<size_t> dense_export{DENSE_EXPORT_LIMIT};
};

Budgets& budgets() {
    static Budgets b;
    return b;
}

// Armed faults and the counters of the owned dense matrices below.
struct Faults {
    std::atomic<long> expire_after_dense{0};  // the n-th next dense allocation arms an expiry
    std::atomic<long> expire_in_lift{0};      // Lift::build expires at its n-th next step
    std::atomic<bool> pending{false};         // the next checkpoint expires
    std::atomic<long> live_dense{0};
    std::atomic<unsigned long> dense_allocations{0};
};

Faults& faults() {
    static Faults f;
    return f;
}

// Counts an armed countdown down; true exactly when it reaches zero.
bool fires(std::atomic<long>& countdown) {
    long n = countdown.load(std::memory_order_relaxed);
    while (n > 0)
        if (countdown.compare_exchange_weak(n, n - 1)) return n == 1;
    return false;
}

// The test-only controlled clock and the deadline probe. Armed, the clock
// lets the active deadline pass at the n-th next checkpoint that runs under
// one, counting the start of a step as its first checkpoint, optionally only
// inside steps with a given action ("verify" for a verification). Without an
// active deadline a checkpoint does not count, as time passing changes
// nothing there. The probe counts the steps that start with and without an
// active deadline. Only atlas_jacobian_testing arms or reads them.
struct DeadlineFaults {
    std::atomic<long> pass_after{0};
    std::mutex lock;             // guards action and message
    std::string action;          // empty: any step
    std::string message;         // replaces the text of a deadline error when not empty
    std::atomic<unsigned long> with_deadline{0}, without_deadline{0};
};

DeadlineFaults& deadline_faults() {
    static DeadlineFaults f;
    return f;
}

// The action of the step that the calling thread runs, for the controlled clock.
thread_local std::string current_step;
thread_local bool in_step = false;

void controlled_clock() {
    DeadlineFaults& c = deadline_faults();
    if (c.pass_after.load(std::memory_order_relaxed) <= 0 || !in_step || !thread_deadline().active) return;
    {
        std::lock_guard<std::mutex> hold(c.lock);
        if (!c.action.empty() && c.action != current_step) return;
    }
    if (fires(c.pass_after)) atlas::expire();
}

// The deadline check before and after each long step. A deadline is
// cooperative: a single library call, such as one echelon form, runs to its
// end and the expiry is noticed here afterwards. An injected expiry is
// observed at the same point.
void checkpoint() {
    if (faults().pending.load(std::memory_order_relaxed) && faults().pending.exchange(false)) throw Expired();
    controlled_clock();
    check_deadline();
}

// One step: an action on a context, one step of an experiment or one
// verification. The scope names the step for the controlled clock; start()
// counts whether a deadline is active and refuses to start the step once that
// deadline has passed, so a step never begins after the experiment expired.
class StepScope {
public:
    explicit StepScope(std::string action) : saved_(std::move(current_step)), saved_in_(in_step) {
        current_step = std::move(action);
        in_step = true;
    }
    ~StepScope() {
        current_step = std::move(saved_);
        in_step = saved_in_;
    }
    StepScope(const StepScope&) = delete;
    StepScope& operator=(const StepScope&) = delete;
    void start() const {
        DeadlineFaults& c = deadline_faults();
        (thread_deadline().active ? c.with_deadline : c.without_deadline).fetch_add(1);
        controlled_clock();
        check_deadline();
    }

private:
    std::string saved_;
    bool saved_in_;
};

// A request refused before an allocation or an export that exceeds a budget.
// The reply carries the details: resource, operation, shape and limit.
struct OverBudget : Limit {
    Json::Value details;
    OverBudget(const std::string& message, Json::Value d) : Limit(message), details(std::move(d)) {}
};

std::string digits(const Z& z) {
    char* text = fmpz_get_str(nullptr, 10, &z.v);
    std::string out(text);
    flint_free(text);
    return out;
}

// Null when `copies` dense matrices of rows by cols fit the dense budgets,
// and otherwise the details of the first budget they exceed: each dimension
// must be a FLINT index, one matrix must stay within the entry budget, and
// all of them within the byte budget at one machine word per entry (an nmod
// residue, or an fmpz while it fits a word). The products are exact integers,
// so no shape can overflow past the check.
Json::Value dense_refusal(const char* operation, size_t rows, size_t cols, size_t copies) {
    Z entries, bytes;
    fmpz_set_ui(&entries.v, rows);
    fmpz_mul_ui(&entries.v, &entries.v, cols);
    fmpz_mul_ui(&bytes.v, &entries.v, copies);
    fmpz_mul_ui(&bytes.v, &bytes.v, sizeof(ulong));
    const size_t entry_limit = budgets().dense_entries, byte_limit = budgets().dense_bytes;
    const char* resource = nullptr;
    size_t limit = 0;
    if (rows > static_cast<size_t>(WORD_MAX) || cols > static_cast<size_t>(WORD_MAX)) {
        resource = "dense_dimension";
        limit = static_cast<size_t>(WORD_MAX);
    } else if (fmpz_cmp_ui(&entries.v, entry_limit) > 0) {
        resource = "dense_entries";
        limit = entry_limit;
    } else if (fmpz_cmp_ui(&bytes.v, byte_limit) > 0) {
        resource = "dense_bytes";
        limit = byte_limit;
    }
    if (!resource) return Json::Value();
    Json::Value d;
    d["resource"] = resource;
    d["operation"] = operation;
    d["rows"] = static_cast<Json::UInt64>(rows);
    d["columns"] = static_cast<Json::UInt64>(cols);
    d["copies"] = static_cast<Json::UInt64>(copies);
    d["entries"] = digits(entries);
    d["estimated_bytes"] = digits(bytes);
    d["limit"] = static_cast<Json::UInt64>(limit);
    d["entry_limit"] = static_cast<Json::UInt64>(entry_limit);
    d["byte_limit"] = static_cast<Json::UInt64>(byte_limit);
    return d;
}

// Refuse, before anything is allocated, a dense step that exceeds the budgets.
void reserve_dense(const char* operation, size_t rows, size_t cols, size_t copies = 1) {
    Json::Value d = dense_refusal(operation, rows, cols, copies);
    if (d.isNull()) return;
    const std::string what = std::string("The ") + operation + " of this " + std::to_string(rows) + " by " +
                             std::to_string(cols) + " matrix ";
    const std::string resource = d["resource"].asString(), limit = std::to_string(d["limit"].asUInt64());
    if (resource == "dense_entries")
        throw OverBudget(what + "exceeds the dense entry limit: " + d["entries"].asString() + " entries, limit " + limit + ".",
                         d);
    if (resource == "dense_bytes")
        throw OverBudget(what + "exceeds the dense byte limit: about " + d["estimated_bytes"].asString() + " bytes for " +
                         std::to_string(copies) + " matrices, limit " + limit + ".", d);
    throw OverBudget(what + "exceeds the largest dense dimension " + limit + ".", d);
}

// Every dense matrix is allocated through these owners. Each one passes
// reserve_dense before FLINT allocates it and is cleared on every exit,
// including a deadline or limit exception. An armed fault turns the n-th
// allocation into an expiry at the next checkpoint, while the matrix is live.
void allocated() {
    faults().live_dense.fetch_add(1);
    faults().dense_allocations.fetch_add(1);
    if (fires(faults().expire_after_dense)) faults().pending = true;
}

struct NmodMatrix {
    nmod_mat_t m;
    NmodMatrix(const char* operation, size_t rows, size_t cols, ulong p) {
        reserve_dense(operation, rows, cols);
        nmod_mat_init(m, static_cast<slong>(rows), static_cast<slong>(cols), p);
        allocated();
    }
    ~NmodMatrix() {
        nmod_mat_clear(m);
        faults().live_dense.fetch_sub(1);
    }
    NmodMatrix(const NmodMatrix&) = delete;
    NmodMatrix& operator=(const NmodMatrix&) = delete;
};

struct FmpzMatrix {
    fmpz_mat_t m;
    FmpzMatrix(const char* operation, size_t rows, size_t cols) {
        reserve_dense(operation, rows, cols);
        fmpz_mat_init(m, static_cast<slong>(rows), static_cast<slong>(cols));
        allocated();
    }
    ~FmpzMatrix() {
        fmpz_mat_clear(m);
        faults().live_dense.fetch_sub(1);
    }
    FmpzMatrix(const FmpzMatrix&) = delete;
    FmpzMatrix& operator=(const FmpzMatrix&) = delete;
};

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
        for (ulong x : e) {
            // The Hilbert numerator packs 16-bit exponents; never truncate one.
            if (x > MAX_DEGREE) throw Limit("Exponent out of range.");
            flat.push_back(static_cast<uint16_t>(x));
        }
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

// The shape budget of a matrix read from a certificate. Its check is sparse,
// but it forms one dense column of length rows for each of its columns.
void check_dense(size_t rows, size_t cols) { reserve_dense("certificate check", rows, cols); }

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
    if (I.empty()) return 1;
    NmodMatrix image("minor", I.size(), I.size(), p);
    checkpoint();
    // Only the selected columns are reduced; rows outside I are skipped by position.
    if (!matrix_residue(A, I, J, p, image.m)) return 0;
    const ulong det = modular::det(image.m);
    checkpoint();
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
    // The residue matrix, and later the pivot columns with their transpose
    // (each at most rows by cols), are refused before anything is allocated.
    reserve_dense("modular rank", A.rows, A.cols, 2);
    ulong p = UWORD(1) << 61;
    for (int attempt = 0; attempt < 8; ++attempt) {
        p = n_nextprime(p, 1);
        slong rank;
        {
            NmodMatrix M("modular rank", A.rows, A.cols, p);
            checkpoint();
            if (!matrix_residue(A, {}, {}, p, M.m)) continue;
            rank = modular::rref(M.m);
            checkpoint();
            if (static_cast<size_t>(rank) != std::min(A.rows, A.cols)) return false;
            out.rank = static_cast<size_t>(rank);
            out.pivots = nmod_pivots(M.m, rank);
        }
        {
            NmodMatrix T("modular rank", static_cast<size_t>(rank), A.rows, p);
            NmodMatrix C("modular rank", A.rows, static_cast<size_t>(rank), p);
            matrix_residue(A, {}, out.pivots, p, C.m);
            nmod_mat_transpose(T.m, C.m);
            checkpoint();
            modular::rref(T.m);
            checkpoint();
            out.pivot_rows = nmod_pivots(T.m, rank);
        }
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
    // The integer matrix and its echelon form, then the transposed pivot
    // columns and their echelon form (rank <= cols rows each): all four are
    // refused together before anything is allocated.
    reserve_dense("exact echelon", A.rows, A.cols, 4);
    {
        FmpzMatrix M("exact echelon", A.rows, A.cols), R("exact echelon", A.rows, A.cols);
        integer_rows(A, M.m);
        Z den;
        checkpoint();
        const slong rank = rational::rref(R.m, &den.v, M.m);
        checkpoint();
        out.rank = static_cast<size_t>(rank);
        out.pivots = echelon_pivots(R.m, rank);
        Q q;
        for (slong k = 0; k < rank; ++k) {
            Sparse row;
            for (slong j = 0; j < fmpz_mat_ncols(R.m); ++j) {
                const fmpz* x = fmpz_mat_entry(R.m, k, j);
                if (fmpz_is_zero(x)) continue;
                fmpq_set_fmpz_frac(q.v, x, &den.v);
                row.emplace_back(static_cast<size_t>(j), q);
            }
            out.coefficients.push_back(std::move(row));
        }
        // Independent rows of C = A[:, J], from the echelon form of its transpose.
        if (rank > 0) {
            FmpzMatrix T("exact echelon", static_cast<size_t>(rank), A.rows);
            FmpzMatrix U("exact echelon", static_cast<size_t>(rank), A.rows);
            for (slong k = 0; k < rank; ++k)
                for (slong i = 0; i < static_cast<slong>(A.rows); ++i)
                    fmpz_set(fmpz_mat_entry(T.m, k, i),
                             fmpz_mat_entry(M.m, i, static_cast<slong>(out.pivots[static_cast<size_t>(k)])));
            Z unused;
            checkpoint();
            const slong again = rational::rref(U.m, &unused.v, T.m);
            checkpoint();
            if (again != rank) internal("The pivot columns of a matrix lost rank.");
            out.pivot_rows = echelon_pivots(U.m, rank);
        }
    }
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

size_t json_size(const Json::Value& value, const char* what);

// The sparse columns of A for export, within the sparse nonzero budget: a
// request may lower the default limit, or raise it up to that budget. With
// dense = true the caller expands every entry, so the full shape must also fit
// the dense presentation budget, however few nonzeros a sparse identity has.
Json::Value matrix_export(const Matrix& A, const Json::Value& request) {
    const size_t budget = budgets().sparse_nonzeros;
    size_t limit = std::min(SPARSE_EXPORT_DEFAULT, budget);
    if (request.isMember("limit")) limit = std::min(json_size(request["limit"], "limit"), budget);
    const Json::Value& dense = request["dense"];
    if (!dense.isNull() && !dense.isBool()) invalid("dense must be true or false.");
    size_t nonzeros = 0;
    for (const Sparse& c : A.columns) nonzeros += c.size();
    Json::Value d;
    d["rows"] = static_cast<Json::UInt64>(A.rows);
    d["columns"] = static_cast<Json::UInt64>(A.cols);
    d["nonzeros"] = static_cast<Json::UInt64>(nonzeros);
    if (nonzeros > limit) {
        d["resource"] = "sparse_nonzeros";
        d["operation"] = "sparse matrix export";
        d["limit"] = static_cast<Json::UInt64>(limit);
        d["budget"] = static_cast<Json::UInt64>(budget);
        throw OverBudget("The matrix has " + std::to_string(nonzeros) + " nonzero entries, above the export limit " +
                         std::to_string(limit) + ".", d);
    }
    if (dense.asBool()) {
        Z entries;
        fmpz_set_ui(&entries.v, A.rows);
        fmpz_mul_ui(&entries.v, &entries.v, A.cols);
        const size_t presentation = budgets().dense_export;
        if (fmpz_cmp_ui(&entries.v, presentation) > 0) {
            d["resource"] = "dense_export_entries";
            d["operation"] = "dense matrix export";
            d["entries"] = digits(entries);
            d["limit"] = static_cast<Json::UInt64>(presentation);
            throw OverBudget("A dense presentation of this " + std::to_string(A.rows) + " by " + std::to_string(A.cols) +
                             " matrix has " + digits(entries) + " entries, above the dense presentation limit " +
                             std::to_string(presentation) + ". Its " + std::to_string(nonzeros) +
                             " nonzero entries remain available as a sparse export.", d);
        }
    }
    return matrix_json(A);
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

// ---------------------------------------------------------------------------
// The certificate schema, version 1. Before any arithmetic the verifier checks
// the claim-defining metadata (kind, version, field, convention and the claim
// text), the type of every field, the dimensions and the sparse indices.
// Every key of a certificate is required or optional for its kind; any other
// key rejects it, so a conflicting claim cannot hide in an unread field. The
// one exception is "extensions", an object the verifier never reads. The claim
// text is optional; when present it must be the claim of the kind.

constexpr const char* FIELD = "QQ";
// The subject of the smoothness premise, in a certificate and in a result alike.
constexpr const char* HYPERSURFACE_SUBJECT = "/hypersurface";
constexpr const char* RANK_CLAIM = "The rank of the matrix over QQ is rank.";
constexpr const char* KERNEL_CLAIM = "The kernel vectors form a basis of the kernel of the matrix over QQ.";
constexpr const char* MEMBERSHIP_CLAIM = "target = sum_i cofactors[i] * dF/dx_i";
constexpr const char* INTERSECTION_CLAIM =
    "left . right = (deg left deg right - c (d-1)^N)/d with raw(left) raw(right) - c det Hess(F) in J";
constexpr const char* RELATION_CLAIM = "sum_j coefficients[j] [classes[j]] = 0 in H^{2p}(X, QQ)";

using Keys = std::initializer_list<const char*>;

// A JSON integer, not a float with an integral value.
bool json_integer(const Json::Value& v) { return v.type() == Json::intValue || v.type() == Json::uintValue; }

size_t schema_index(const Json::Value& v, const std::string& what) {
    if (!json_integer(v) || !v.isUInt64()) invalid(what + " must be a nonnegative integer.");
    return v.asUInt64();
}

bool schema_rational(const Json::Value& v) { return v.isString() || (json_integer(v) && v.isInt64()); }

void schema_keys(const Json::Value& c, Keys required, Keys optional, bool extensions, const std::string& what) {
    if (!c.isObject()) invalid(what + " must be an object.");
    for (const char* key : required)
        if (!c.isMember(key)) invalid(what + " lacks the required field " + key + ".");
    for (const auto& name : c.getMemberNames()) {
        bool known = extensions && name == "extensions";
        for (const char* key : required) known = known || name == key;
        for (const char* key : optional) known = known || name == key;
        if (!known) invalid(what + " has the unknown field " + name + ".");
    }
    if (c.isMember("extensions") && !c["extensions"].isObject()) invalid(what + ": extensions must be an object.");
}

// kind, version, field and claim. With field_required false an absent field is
// inherited from a nested certificate; a present one is checked all the same.
void schema_header(const Json::Value& c, const char* kind, const char* claim, bool field_required,
                   const std::string& what) {
    if (!c.isObject()) invalid(what + " must be an object.");
    if (!c["kind"].isString() || c["kind"].asString() != kind) invalid(what + " must have kind " + kind + ".");
    if (!json_integer(c["version"]) || !c["version"].isInt64() || c["version"].asInt64() != CERTIFICATE_VERSION)
        invalid(what + " has a missing or unsupported version; this verifier reads version " +
                std::to_string(CERTIFICATE_VERSION) + ", written as an integer.");
    if (field_required || c.isMember("field")) {
        if (!c["field"].isString()) invalid(what + " must name its coefficient field as a string (field).");
        if (c["field"].asString() != FIELD)
            invalid(what + " is over the unsupported field " + c["field"].asString() + "; certificates are checked over QQ.");
    }
    if (c.isMember("claim") && (!c["claim"].isString() || c["claim"].asString() != claim))
        invalid(what + ": the claim text differs from the claim of a " + kind + " certificate.");
}

void schema_sparse(const Json::Value& v, size_t length, const std::string& what) {
    if (!v.isArray()) invalid(what + " must be an array of [index, value] pairs.");
    size_t last = 0;
    for (Json::ArrayIndex k = 0; k < v.size(); ++k) {
        const Json::Value& item = v[k];
        if (!item.isArray() || item.size() != 2) invalid(what + " has an entry that is not an [index, value] pair.");
        const size_t i = schema_index(item[0], what + ": a sparse index");
        if (i >= length)
            invalid(what + " has the index " + std::to_string(i) + ", out of range for length " + std::to_string(length) + ".");
        if (k && i <= last) invalid(what + ": sparse indices must increase.");
        if (!schema_rational(item[1])) invalid(what + ": a sparse value is a rational number written as a string.");
        last = i;
    }
}

void schema_matrix(const Json::Value& m, const std::string& what) {
    schema_keys(m, {"rows", "columns", "entries"}, {}, false, what + " matrix");
    const size_t rows = schema_index(m["rows"], what + " matrix rows");
    const size_t cols = schema_index(m["columns"], what + " matrix columns");
    const Json::Value& entries = m["entries"];
    if (!entries.isArray() || entries.size() != cols)
        invalid(what + " matrix must list exactly one sparse column per column.");
    for (const auto& column : entries) schema_sparse(column, rows, what + " matrix column");
}

void schema_indices(const Json::Value& v, size_t count, size_t bound, const std::string& what) {
    if (!v.isArray()) invalid(what + " must be an array of indices.");
    if (v.size() != count) invalid(what + " must list exactly rank indices.");
    for (const auto& item : v)
        if (schema_index(item, what) >= bound) invalid(what + " has an index out of range.");
}

// A matrix-rank certificate: its metadata, fields, dimensions and indices.
void schema_rank(const Json::Value& c, const std::string& what) {
    schema_header(c, "matrix-rank", RANK_CLAIM, true, what);
    schema_keys(c, {"kind", "version", "field", "matrix", "rank", "pivot_columns", "pivot_rows", "coefficients", "prime"},
                {"claim"}, true, what);
    schema_matrix(c["matrix"], what);
    const size_t rows = c["matrix"]["rows"].asUInt64(), cols = c["matrix"]["columns"].asUInt64();
    const size_t rank = schema_index(c["rank"], what + ": rank");
    if (rank > std::min(rows, cols)) invalid(what + " claims a rank above the number of rows or columns.");
    schema_indices(c["pivot_columns"], rank, cols, what + ": pivot_columns");
    schema_indices(c["pivot_rows"], rank, rows, what + ": pivot_rows");
    const Json::Value& coefficients = c["coefficients"];
    if (!coefficients.isArray()) invalid(what + ": coefficients must be an array of sparse rows.");
    if (coefficients.size() != rank && !(coefficients.empty() && rank == rows))
        invalid(what + " must give one coefficient row per pivot, or none when the rank equals the number of rows.");
    for (const auto& row : coefficients) schema_sparse(row, cols, what + ": a coefficient row");
    const Json::Value& prime = c["prime"];
    if (!prime.isString() || !decimal(prime.asString(), false)) invalid(what + ": the prime must be a decimal string.");
    Z p;
    if (fmpz_set_str(&p.v, prime.asString().c_str(), 10) != 0 || !fmpz_abs_fits_ui(&p.v))
        invalid(what + ": the prime must be below 2^64.");
}

Json::Value rank_certificate(const Matrix& A, const RankData& data) {
    Json::Value c;
    c["kind"] = "matrix-rank";
    c["version"] = CERTIFICATE_VERSION;
    c["field"] = FIELD;
    c["claim"] = RANK_CLAIM;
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

// Read after schema_rank has accepted the certificate.
RankData read_rank_certificate(const Json::Value& c, const Matrix& A) {
    RankData data;
    data.rank = json_size(c["rank"], "rank");
    data.pivots = read_indices(c["pivot_columns"]);
    data.pivot_rows = read_indices(c["pivot_rows"]);
    const Json::Value& rows = c["coefficients"];
    if (!rows.isArray()) invalid("A rank certificate lists its coefficient rows.");
    for (const auto& row : rows) data.coefficients.push_back(read_sparse(row, A.cols));
    Z p;
    fmpz_set_str(&p.v, c["prime"].asString().c_str(), 10);
    data.prime = fmpz_get_ui(&p.v);
    return data;
}

Json::Value kernel_certificate(const Matrix& A, const RankData& data, const Json::Value& vectors) {
    Json::Value c;
    c["kind"] = "matrix-kernel";
    c["version"] = CERTIFICATE_VERSION;
    c["field"] = FIELD;
    c["claim"] = KERNEL_CLAIM;
    c["rank_certificate"] = rank_certificate(A, data);
    c["kernel"] = vectors;
    return c;
}

// ---------------------------------------------------------------------------
// Cofactors of membership in the ideal of the partial derivatives, by a
// homogeneous Buchberger algorithm that records each element in terms of the
// generators. The certificates are checked by multiplying them out.

class Lift {
public:
    Lift(const Space& space, std::vector<QP> generators) : S_(space), generators_(std::move(generators)) {}

    // A failure leaves this object partial; Context::lift publishes it only after build returns.
    void build() {
        checkpoint();
        for (size_t i = 0; i < generators_.size(); ++i) {
            if (generators_[i].zero()) continue;
            Element e{generators_[i], unit_cofactors(i), {}};
            insert(std::move(e));
            step();
        }
        size_t work = 0;
        while (!pairs_.empty()) {
            auto it = pairs_.begin();
            const auto [degree, i, j] = *it;
            (void)degree;
            pairs_.erase(it);
            tick(work);
            step();
            if (chain(i, j)) continue;
            Element s = spoly(i, j);
            top_reduce(s);
            if (!s.p.zero()) insert(std::move(s));
        }
        checkpoint();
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

    // An expiry injected by the testing entry point, after a generator or an S-pair.
    static void step() {
        if (fires(faults().expire_in_lift)) throw Expired();
    }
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

// A class specification names exactly one of {"cycle": {"equations": [...],
// "cofactors": [...]}}, {"polarization": true}, {"combination": [[c, spec], ...]}
// or, inside a context, {"id": k}. Returns that key after checking its value;
// the summands of a combination are checked as they are read.
std::string spec_kind(const Json::Value& spec, bool ids) {
    const std::string kinds = ids ? "cycle, polarization, combination or id" : "cycle, polarization or combination";
    if (!spec.isObject()) invalid("A class specification must be an object.");
    if (spec.size() != 1) {
        std::string names;
        for (const auto& name : spec.getMemberNames()) names += (names.empty() ? "" : ", ") + name;
        invalid("A class specification gives exactly one of " + kinds + "; this one gives " +
                (names.empty() ? std::string("none") : names) + ".");
    }
    const std::string kind = spec.getMemberNames()[0];
    const Json::Value& value = spec[kind];
    if (kind == "polarization") {
        if (!value.isBool() || !value.asBool()) invalid("The polarization is specified as {\"polarization\": true}.");
    } else if (kind == "cycle") {
        if (!value.isObject() || value.size() != 2 || !value.isMember("equations") || !value.isMember("cofactors"))
            invalid("A cycle specification gives exactly its equations and cofactors.");
        if (!value["equations"].isArray() || !value["cofactors"].isArray())
            invalid("A cycle specification lists its equations and cofactors as arrays.");
    } else if (kind == "combination") {
        if (!value.isArray() || value.empty()) invalid("A combination lists [coefficient, class] pairs.");
        for (const auto& term : value) {
            if (!term.isArray() || term.size() != 2) invalid("A combination term is [coefficient, class].");
            if (!schema_rational(term[0])) invalid("A combination coefficient is a rational number written as a string.");
        }
    } else if (kind == "id" && ids) {
        if (!json_integer(value) || !value.isUInt64()) invalid("A class id must be a nonnegative integer.");
    } else {
        invalid("A class specification gives exactly one of " + kinds + ", not " + kind + ".");
    }
    return kind;
}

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
    MonomialIndex index;         // lossless: keyed by every byte of every exponent
    size_t bytes = 0;            // estimated bytes, while it is cached
    unsigned long long used = 0;  // when the cache last returned it
};

std::string key(const Exp& e) { return exponent_key(e); }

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

// ---------------------------------------------------------------------------
// Retained results: the classes and operators that a context keeps between
// calls, with their accounting. Nothing here is mathematical.

// Estimated bytes of retained values: the inline structures, their arrays and
// the limbs of large integers, without allocator overhead.
size_t fmpz_bytes(const fmpz* x) {
    return COEFF_IS_MPZ(*x) ? sizeof(__mpz_struct) + fmpz_size(x) * sizeof(mp_limb_t) : 0;
}
size_t q_bytes(const Q& q) { return sizeof(Q) + fmpz_bytes(fmpq_numref(q.v)) + fmpz_bytes(fmpq_denref(q.v)); }
size_t qp_bytes(const QP& f) {
    const fmpz_mpoly_struct* z = f.p->zpoly;
    size_t out = sizeof(QP) + fmpz_bytes(fmpq_numref(f.p->content)) + fmpz_bytes(fmpq_denref(f.p->content));
    const size_t words = (static_cast<size_t>(z->bits) * static_cast<size_t>(f.S->n) + FLINT_BITS - 1) / FLINT_BITS;
    out += static_cast<size_t>(z->alloc) * (sizeof(fmpz) + sizeof(ulong) * words);
    for (slong i = 0; i < z->length; ++i) out += fmpz_bytes(z->coeffs + i);
    return out;
}
size_t json_bytes(const Json::Value& v) {
    size_t out = sizeof(Json::Value);
    if (v.isString()) {
        const char *begin = nullptr, *end = nullptr;
        if (v.getString(&begin, &end)) out += static_cast<size_t>(end - begin) + 1;
    } else if (v.isArray() || v.isObject()) {
        for (auto it = v.begin(); it != v.end(); ++it) out += json_bytes(*it) + (v.isObject() ? it.name().size() + 32 : 0);
    }
    return out;
}
size_t sparse_bytes(const std::vector<Sparse>& columns) {
    size_t out = columns.capacity() * sizeof(Sparse);
    for (const Sparse& c : columns) {
        out += c.capacity() * sizeof(Entry);
        for (const Entry& e : c) out += q_bytes(e.second) - sizeof(Q);
    }
    return out;
}
size_t retained_bytes(const ClassData& c) {
    return sizeof(ClassData) + c.kind.capacity() + qp_bytes(c.raw) + q_bytes(c.degree) + json_bytes(c.spec) +
           json_bytes(c.hypotheses);
}
size_t rank_bytes(const RankData& r) {
    return sizeof(RankData) + (r.pivots.capacity() + r.pivot_rows.capacity()) * sizeof(size_t) + sparse_bytes(r.coefficients);
}
size_t retained_bytes(const Operator& op) {
    return sizeof(Operator) + qp_bytes(op.factor) + sparse_bytes(op.matrix.columns) + (op.rank ? rank_bytes(*op.rank) : 0);
}
size_t piece_bytes(const Piece& P) {
    size_t out = sizeof(Piece) + P.monomials.capacity() * sizeof(Exp) + P.index.bucket_count() * sizeof(void*);
    for (const Exp& e : P.monomials) out += e.capacity() * sizeof(ulong);
    for (const auto& entry : P.index)
        out += 2 * sizeof(void*) + sizeof(entry) + (entry.first.size() > 15 ? entry.first.capacity() + 1 : 0);
    return out;
}

// What an object's estimate depends on after it is published: an operator
// gains rank and kernel data when they are first requested.
struct Grown {
    const void* rank = nullptr;
    size_t rows = 0;
    bool operator!=(const Grown& o) const { return rank != o.rank || rows != o.rows; }
};
Grown grown(const ClassData&) { return {}; }
Grown grown(const Operator& op) { return {op.rank.get(), op.rank ? op.rank->coefficients.size() : 0}; }

constexpr size_t RETAINED_CLASSES = 65536;          // live classes of one context
constexpr size_t RETAINED_OPERATORS = 4096;         // live operators of one context
constexpr size_t RETAINED_BYTES = size_t(1) << 30;  // estimated bytes of both together, rank caches included
constexpr size_t CACHED_PIECES = 1024;              // nonempty graded pieces cached by one context
constexpr size_t CACHED_PIECE_BYTES = size_t(1) << 28;  // their estimated bytes

struct Retention {
    size_t classes = RETAINED_CLASSES, operators = RETAINED_OPERATORS, bytes = RETAINED_BYTES;  // limits
    size_t used = 0;  // estimated bytes of the live classes and operators
};

// The objects of one kind, by id. Ids follow creation order and are never
// reused, so {"id": k} keeps naming the k-th class of a context. Each reply
// that names a new object, or a class reply for an existing id, hands its
// caller one reference; release returns one. An object is destroyed when its
// last reference is returned or with its context. Admission against the
// limits happens before an object is published, and before a live object
// gains data (grow), so a refusal keeps every existing object as it was.
template<class T>
class Retained {
public:
    Retained(Retention& budget, size_t Retention::*limit, const char* noun) : budget_(budget), limit_(limit), noun_(noun) {}
    Retained(const Retained&) = delete;
    Retained& operator=(const Retained&) = delete;

    size_t size() const { return issued_; }  // ids issued, live or released
    size_t live() const { return slots_.size(); }
    size_t bytes() const { return bytes_; }
    // Bytes the budget can still take: none once the usage reaches the limit.
    size_t room() const { return budget_.used < budget_.bytes ? budget_.bytes - budget_.used : 0; }
    template<class F>
    void each(F&& f) const {
        for (const auto& entry : slots_) f(*entry.second.object);
    }

    T& operator[](size_t id) {
        const auto it = slots_.find(id);
        if (it == slots_.end()) missing(id);
        return *it->second.object;
    }
    const T& operator[](size_t id) const {
        const auto it = slots_.find(id);
        if (it == slots_.end()) missing(id);
        return *it->second.object;
    }
    T* back() { return &(*this)[issued_ - 1]; }  // the newest object, as from a vector of pointers

    // Refuse before an object is built when a limit is already reached.
    void admit() {
        refresh();
        if (slots_.size() >= budget_.*limit_) full();
        if (budget_.used >= budget_.bytes) over(0);
    }
    void push_back(T value) { push_back(std::make_unique<T>(std::move(value))); }
    void push_back(std::unique_ptr<T> object) {
        admit();
        const size_t size = retained_bytes(*object);
        if (size > room()) over(size);
        const Grown version = grown(*object);
        slots_.emplace(issued_, Slot{std::move(object), 1, size, version});
        ++issued_;  // only once the object is published
        bytes_ += size;
        budget_.used += size;
    }
    void retain(size_t id) {
        (*this)[id];
        ++slots_.find(id)->second.references;
    }
    // Return one reference: 1 when the object was destroyed, 0 when it is
    // still referenced, -1 when the id names no live object.
    int release(size_t id) {
        const auto it = slots_.find(id);
        if (it == slots_.end()) return -1;
        if (--it->second.references > 0) return 0;
        bytes_ -= it->second.bytes;
        budget_.used -= it->second.bytes;
        slots_.erase(it);
        ++destroyed_;
        return 1;
    }
    // Publish data that the live object id gains, such as an operator's rank
    // cache: size is the object's estimate once commit has run. Growth beyond
    // the byte limit is refused before commit, so the object keeps its earlier
    // data and the accounting stays exact; commit must not throw.
    template<class Commit>
    void grow(size_t id, size_t size, const char* what, Commit&& commit) {
        refresh();
        (*this)[id];
        Slot& slot = slots_.find(id)->second;
        if (size > slot.bytes && size - slot.bytes > room()) refuse_growth(id, size - slot.bytes, what, "about");
        commit();
        bytes_ = bytes_ - slot.bytes + size;
        budget_.used = budget_.used - slot.bytes + size;
        slot.bytes = size;
        slot.version = grown(*slot.object);
    }
    // Refuse before computing data for the live object id when even its
    // smallest form, extra bytes, cannot be kept.
    void require_room(size_t id, size_t extra, const char* what) {
        refresh();
        (*this)[id];
        if (extra > room()) refuse_growth(id, extra, what, "at least");
    }
    // Account for data that live objects gained since they were published.
    void refresh() {
        for (auto& entry : slots_) {
            Slot& slot = entry.second;
            const Grown version = grown(*slot.object);
            if (!(version != slot.version)) continue;
            const size_t size = retained_bytes(*slot.object);
            bytes_ = bytes_ - slot.bytes + size;
            budget_.used = budget_.used - slot.bytes + size;
            slot.bytes = size;
            slot.version = version;
        }
    }
    Json::Value report() {
        refresh();
        Json::Value out;
        out["live"] = static_cast<Json::UInt64>(slots_.size());
        out["issued"] = static_cast<Json::UInt64>(issued_);
        out["limit"] = static_cast<Json::UInt64>(budget_.*limit_);
        out["bytes"] = static_cast<Json::UInt64>(bytes_);
        out["destroyed"] = static_cast<Json::UInt64>(destroyed_);
        return out;
    }

private:
    struct Slot {
        std::unique_ptr<T> object;
        size_t references = 1;
        size_t bytes = 0;
        Grown version;
    };
    [[noreturn]] void missing(size_t id) const {
        if (id >= issued_) invalid("Unknown " + std::string(noun_) + " id " + std::to_string(id) + ".");
        invalid("The " + std::string(noun_) + " " + std::to_string(id) + " was released.");
    }
    [[noreturn]] void full() const {
        throw Failure("resource_exhausted", "The context already retains " + std::to_string(slots_.size()) + " live " +
                      noun_ + " values, its limit of " + std::to_string(budget_.*limit_) +
                      ". Release some (drop their values or use the release action) or raise the limit with the "
                      "resources action.");
    }
    [[noreturn]] void refuse_growth(size_t id, size_t extra, const char* what, const char* bound) const {
        Json::Value d;
        d["resource"] = "retained_bytes";
        d["operation"] = what;
        d[noun_] = static_cast<Json::UInt64>(id);
        d["estimated_bytes"] = static_cast<Json::UInt64>(extra);
        d["retained_bytes"] = static_cast<Json::UInt64>(budget_.used);
        d["limit"] = static_cast<Json::UInt64>(budget_.bytes);
        throw OverBudget("Keeping the " + std::string(what) + " of " + noun_ + " " + std::to_string(id) +
                         " would raise the estimated retained storage of the context from " +
                         std::to_string(budget_.used) + " by " + bound + " " + std::to_string(extra) +
                         " bytes, above its limit of " + std::to_string(budget_.bytes) + ". The " + noun_ +
                         " keeps its earlier data. Release classes or operators or raise the limit with the "
                         "resources action.", d);
    }
    [[noreturn]] void over(size_t size) const {
        throw Failure("resource_exhausted", "Keeping this " + std::string(noun_) + " would raise the estimated retained "
                      "storage of the context from " + std::to_string(budget_.used) + " to more than " +
                      std::to_string(budget_.bytes) + " bytes (the new value takes about " + std::to_string(size) +
                      "). Release classes or operators or raise the limit with the resources action.");
    }

    Retention& budget_;
    size_t Retention::*limit_;
    const char* noun_;
    std::unordered_map<size_t, Slot> slots_;
    size_t issued_ = 0, bytes_ = 0, destroyed_ = 0;
};

// The classes that one action constructs from literal and nested
// specifications. Each is published with the one reference that publication
// gives it, and that reference belongs to the action: publish hands it to the
// reply, and every other one is returned when the action ends, whether it
// succeeds or fails. So a combination keeps copies of its parts but not the
// parts, an intersection or a relation keeps none of its literal operands,
// and a failure at any stage leaves only the classes that existed before.
// Classes named by {"id": k} are borrowed: their references never change
// here. Ids are never reissued, so the id of a returned class keeps naming
// it and a later {"id": k} for it is refused as released.
class Temporaries {
public:
    explicit Temporaries(Retained<ClassData>& classes, size_t& released) : classes_(classes), released_(released) {}
    Temporaries(const Temporaries&) = delete;
    Temporaries& operator=(const Temporaries&) = delete;
    ~Temporaries() {
        for (auto it = made_.rbegin(); it != made_.rend(); ++it)
            if (classes_.release(*it) > 0) ++released_;
    }
    // reserve before a class is published, so that add cannot fail after it.
    void reserve() { made_.reserve(made_.size() + 1); }
    size_t add(size_t id) noexcept {
        made_.push_back(id);
        return id;
    }
    bool owns(size_t id) const { return std::find(made_.begin(), made_.end(), id) != made_.end(); }
    // The reply takes this class's reference; nothing can fail after this.
    void publish(size_t id) { made_.erase(std::find(made_.begin(), made_.end(), id)); }

private:
    Retained<ClassData>& classes_;
    size_t& released_;
    std::vector<size_t> made_;
};

// The limits and counters of a context's graded-piece cache. A piece is
// recomputed on demand with the same deterministic basis, so evicting one
// never changes an operator matrix, a class, a coordinate or a basis listing.
// An empty piece, as for every negative or out-of-range degree, is never
// kept. A call may refer to any number of pieces; when it ends nothing refers
// to them, and the least recently used pieces are evicted until the cache
// meets both limits again.
struct PieceCache {
    size_t count = CACHED_PIECES, bytes = CACHED_PIECE_BYTES;  // limits
    size_t used = 0;                                           // estimated bytes of the cached pieces
    size_t evicted = 0, empty = 0;  // pieces evicted; empty pieces computed and not kept
    unsigned long long clock = 0;
};

// Contexts alive in this process, open or closed with a call still running.
std::atomic<size_t> live_contexts{0};
struct LiveContext {
    LiveContext() { ++live_contexts; }
    ~LiveContext() { --live_contexts; }
    LiveContext(const LiveContext&) = delete;
    LiveContext& operator=(const LiveContext&) = delete;
};

class Context {
public:
    LiveContext alive;  // first: counted before and after everything else
    std::mutex lock;    // serializes the calls on this context; taken after the registry lock is released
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
    // The deadline of the request that opened this context, for the calls that share its allowance (run_step).
    std::optional<std::chrono::steady_clock::time_point> deadline;
    std::map<long, Piece> pieces;
    PieceCache piece_cache;
    std::map<long, Piece> empty_pieces;  // the empty pieces of the running call
    Retention retention;
    Retained<ClassData> classes{retention, &Retention::classes, "class"};
    Retained<Operator> operators{retention, &Retention::operators, "operator"};
    size_t temporaries_released = 0;  // classes that actions constructed and did not return
    size_t rank_refusals = 0;         // rank caches refused at the byte limit
    // Releases queued by atlas_jacobian_release without the context lock and
    // applied under it at the start of the next call. pending_lock is a leaf.
    std::mutex pending_lock;
    std::vector<std::pair<bool, size_t>> pending;  // (is an operator, id)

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
        // The Hilbert function evaluates binomial(N - 1 + k, N - 1) in a long.
        if (k > LONG_MAX - N) throw Limit("The degree " + std::to_string(k) + " is out of range.");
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

    // The standard monomial basis of degree k. The reference stays valid until
    // the end of the running call, when trim_pieces may evict the piece.
    Piece& piece(long k) {
        auto found = pieces.find(k);
        if (found != pieces.end()) {
            found->second.used = ++piece_cache.clock;
            return found->second;
        }
        auto empty = empty_pieces.find(k);
        if (empty != empty_pieces.end()) return empty->second;
        Piece P;
        P.degree = k;
        if (k >= 0) {
            std::vector<long> bound(static_cast<size_t>(N));
            for (int v = 0; v < N; ++v)
                bound[static_cast<size_t>(v)] = pure_power[static_cast<size_t>(v)] > 0
                    ? std::min(k, pure_power[static_cast<size_t>(v)] - 1) : k;
            // suffix[v] bounds the degree that coordinates v, ..., N-1 can take; it saturates at LONG_MAX.
            std::vector<long> suffix(static_cast<size_t>(N) + 1, 0);
            for (int v = N - 1; v >= 0; --v) {
                long& s = suffix[static_cast<size_t>(v)];
                if (__builtin_add_overflow(suffix[static_cast<size_t>(v) + 1], bound[static_cast<size_t>(v)], &s)) s = LONG_MAX;
            }
            Exp e(static_cast<size_t>(N), 0);
            size_t visits = 0;
            enumerate(0, k, bound, suffix, e, P, visits);
            std::sort(P.monomials.begin(), P.monomials.end(), grevlex_greater);
            // Distinct monomials of one degree are strictly ordered, and their keys are distinct.
            for (size_t i = 1; i < P.monomials.size(); ++i)
                if (!grevlex_greater(P.monomials[i - 1], P.monomials[i]))
                    internal("The standard monomials of degree " + std::to_string(k) + " repeat a monomial.");
            if (!index_monomials(P.monomials, P.index))
                internal("Two standard monomials of degree " + std::to_string(k) + " received one index key.");
        }
        if (std::to_string(P.monomials.size()) != piece_dimension(k))
            internal("The standard monomials of degree " + std::to_string(k) + " disagree with the Hilbert function.");
        if (P.monomials.empty()) {
            ++piece_cache.empty;
            return empty_pieces.emplace(k, std::move(P)).first->second;
        }
        P.bytes = piece_bytes(P);
        P.used = ++piece_cache.clock;
        Piece& kept = pieces.emplace(k, std::move(P)).first->second;
        piece_cache.used += kept.bytes;
        return kept;
    }

    // Called when a call ends and nothing refers to a piece: drop the call's
    // empty pieces and evict the least recently used pieces until the cache
    // meets its limits.
    void trim_pieces() noexcept {
        empty_pieces.clear();
        while (!pieces.empty() && (pieces.size() > piece_cache.count || piece_cache.used > piece_cache.bytes)) {
            auto oldest = pieces.begin();
            for (auto it = pieces.begin(); it != pieces.end(); ++it)
                if (it->second.used < oldest->second.used) oldest = it;
            piece_cache.used -= oldest->second.bytes;
            pieces.erase(oldest);
            ++piece_cache.evicted;
        }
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
        out["smoothness"] = smoothness_evidence();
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

    // The smoothness decision and the evidence read from the basis of J.
    Json::Value smoothness_evidence() const {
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
        return evidence;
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

    // The lifting basis is built in a local owner and published only when
    // complete, so a deadline or a failure leaves no partial basis behind.
    Lift& lift() {
        if (!lift_) {
            require_smooth("A membership certificate");
            auto candidate = std::make_unique<Lift>(*space, grad);
            candidate->build();
            lift_ = std::move(candidate);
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

    // Resolve a class specification. {"id": k} borrows a live class; any other
    // specification creates a class, and its nested parts, owned by made.
    size_t make_class(const Json::Value& spec, Temporaries& made) {
        const std::string kind = spec_kind(spec, true);
        if (kind == "id") {
            const size_t id = json_size(spec["id"], "A class id");
            if (id >= classes.size()) invalid("Unknown class id.");
            return id;
        }
        classes.admit();  // refuse before any work when a limit is reached
        require_smooth("A cycle class");
        if (N % 2) unsupported("Classes of middle dimensional cycles need an even dimensional hypersurface.");
        ClassData data{"", QP(*space), Q(), Json::Value(), Json::Value(Json::arrayValue)};
        if (kind == "polarization") {
            data.kind = "polarization";
            data.degree = Q(d);
            data.spec["polarization"] = true;
        } else if (kind == "cycle") {
            data.kind = "cycle";
            CycleData cycle = cycle_data(F, d, spec["cycle"]);
            check_complete_intersection(cycle, data.hypotheses);
            // Each premise is bound to this class's specification, its field and convention.
            for (auto& h : data.hypotheses) {
                h["subject"] = "";
                h["field"] = FIELD;
                h["convention"] = CONVENTION;
                h["status"] = "computed_at_creation";
            }
            data.raw = std::move(cycle.determinant);
            data.degree = cycle.degree;
            Json::Value written;
            written["equations"] = rows_json(cycle.equations);
            written["cofactors"] = rows_json(cycle.cofactors);
            data.spec["cycle"] = written;
        } else {
            data.kind = "combination";
            const Json::Value& terms = spec["combination"];
            Json::Value written(Json::arrayValue);
            for (Json::ArrayIndex k = 0; k < terms.size(); ++k) {
                const Json::Value& term = terms[k];
                const Q c = json_q(term[0]);
                const size_t id = make_class(term[1], made);
                const ClassData& part = classes[id];
                data.raw = data.raw + scaled(part.raw, c);
                Q t;
                fmpq_mul(t.v, c.v, part.degree.v);
                fmpq_add(data.degree.v, data.degree.v, t.v);
                Json::Value item(Json::arrayValue);
                item.append(c.str());
                item.append(part.spec);
                written.append(item);
                // The premises of a summand move below its place in this specification.
                for (Json::Value h : part.hypotheses) {
                    h["subject"] = "/combination/" + std::to_string(k) + "/1" + h["subject"].asString();
                    data.hypotheses.append(h);
                }
            }
            data.spec["combination"] = written;
        }
        made.reserve();
        classes.push_back(std::move(data));
        return made.add(classes.size() - 1);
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

    struct Operand {
        size_t id;
        std::string path;        // JSON pointer to the class specification in the exported record
        Json::Value applies_to;  // null inside a class record
    };

    // The premises of Theorem 1.1 and Corollary 8.1 for these classes, each
    // bound by a JSON pointer to the definition it concerns, with its field and
    // convention: every cycle's premises below its class, then the smoothness
    // of X at /hypersurface. All were computed when the classes were created.
    // A pointer resolves against the result that lists the premises, which
    // holds those definitions (see definitions), as a certificate does.
    Json::Value premises(const std::vector<Operand>& operands) const {
        Json::Value list(Json::arrayValue);
        bool tagged = false;
        for (const Operand& o : operands) {
            tagged = tagged || !o.applies_to.isNull();
            for (Json::Value h : classes[o.id].hypotheses) {
                h["subject"] = o.path + h["subject"].asString();
                if (!o.applies_to.isNull()) h["applies_to"] = o.applies_to;
                list.append(h);
            }
        }
        Json::Value smoothness = smoothness_evidence();
        smoothness["subject"] = HYPERSURFACE_SUBJECT;
        smoothness["field"] = FIELD;
        smoothness["convention"] = CONVENTION;
        smoothness["status"] = "computed_at_creation";
        if (tagged) smoothness["applies_to"] = "hypersurface";
        list.append(smoothness);
        return list;
    }

    // The definitions named by the premises of a class, intersection or
    // relation result, written at its root with the keys of a certificate: the
    // field, the number of coordinates and the hypersurface, a row in
    // x_0, ..., x_{N-1}. The caller adds the class specifications.
    void definitions(Json::Value& out) const {
        out["field"] = FIELD;
        out["variables"] = N;
        out["hypersurface"] = write_row(F);
    }

    Json::Value class_json(size_t id, bool polynomials) {
        const ClassData& c = classes[id];
        const long p = N / 2 - 1;
        Json::Value out;
        out["class"] = static_cast<Json::UInt64>(id);
        out["kind"] = c.kind;
        out["spec"] = c.spec;
        definitions(out);
        out["basis_order"] = BASIS_ORDER;  // of the coordinates below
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
        out["hypotheses"] = premises({{id, "/spec", Json::Value()}});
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
        definitions(out);
        out["left"] = A.spec;
        out["right"] = B.spec;
        const Json::Value hypotheses = premises({{a, "/left", "left"}, {b, "/right", "right"}});
        out["hypotheses"] = hypotheses;
        out["evidence"] = "exact_computation";
        if (certify) {
            const QP target = product - scaled(hessian_determinant(), c);
            Json::Value cert;
            cert["kind"] = "intersection-number";
            cert["version"] = CERTIFICATE_VERSION;
            cert["field"] = FIELD;
            cert["convention"] = CONVENTION;
            cert["claim"] = INTERSECTION_CLAIM;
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
        std::vector<Operand> operands;
        for (size_t j = 0; j < ids.size(); ++j) {
            specs.append(classes[ids[j]].spec);
            operands.push_back({ids[j], "/classes/" + std::to_string(j), static_cast<Json::UInt64>(j)});
        }
        const Json::Value hypotheses = premises(operands);
        out["hypotheses"] = hypotheses;
        definitions(out);
        out["classes"] = specs;
        out["basis_order"] = BASIS_ORDER;  // of the rows after the first in the kernel certificate's matrix
        Json::Value vectors(Json::arrayValue);
        for (const Sparse& v : kernel) vectors.append(sparse_json(v));
        out["kernel_certificate"] = kernel_certificate(A, data, vectors);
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
                cert["field"] = FIELD;
                cert["convention"] = CONVENTION;
                cert["claim"] = RELATION_CLAIM;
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

    // declared is the multiplier's stated degree or null. A nonzero multiplier
    // must have that degree; a zero one takes it. An untyped zero has degree 0,
    // so its map goes from the source degree to itself. The degree is fixed
    // before reduction: a multiplier that reduces to zero keeps its grading.
    Operator& multiplication(const QP& factor, long source, const Json::Value& declared) {
        long e = homogeneous_degree(factor);
        if (e == -2) invalid("A multiplication map needs a homogeneous multiplier.");
        if (!declared.isNull()) {
            if (!declared.isInt64()) invalid("degree must be an integer.");
            const long given = static_cast<long>(declared.asInt64());
            if (e >= 0 && given != e)
                invalid("The multiplier has degree " + std::to_string(e) + ", not its declared degree " +
                        std::to_string(given) + ".");
            e = given;
        } else if (e == -1) {
            e = 0;
        }
        long target = 0;
        if (__builtin_add_overflow(source, e, &target))
            invalid("The target degree " + std::to_string(source) + " + " + std::to_string(e) + " is out of range.");
        auto op = std::make_unique<Operator>(Operator{source, target, factor, {}, nullptr});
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

// Open contexts. A handle is a registry token (handle_registry.hpp) whose top
// byte is CONTEXT_KIND. Lock order: a call takes a strong reference under the
// registry lock, releases that lock, and only then takes the context lock;
// under the context lock it may take the registry lock or a pending_lock
// briefly, since both are leaves.
constexpr std::uint8_t CONTEXT_KIND = 0x4a;
std::atomic<size_t> calls_in_flight{0};  // admitted calls that have not returned
thread_local bool fork_locked = false;

HandleRegistry<Context>& contexts();
void fork_prepare() noexcept {
    try {
        contexts().lock_for_fork();
        fork_locked = true;
    } catch (...) {
        fork_locked = false;
    }
}
void fork_resume() noexcept {
    if (!fork_locked) return;
    fork_locked = false;
    contexts().unlock_after_fork();
}
HandleRegistry<Context>& contexts() {
    // Never destroyed: a call may still be running on another thread at exit.
    static HandleRegistry<Context>* registry = [] {
        auto* made = new HandleRegistry<Context>(CONTEXT_KIND);
        pthread_atfork(fork_prepare, fork_resume, fork_resume);
        return made;
    }();
    return *registry;
}

// {"action": "resources", "limits"?: {"classes", "operators", "bytes",
// "piece_count", "piece_bytes"}}: the retained storage of the context and of
// the process, after setting any limits. Lower piece limits evict at once;
// lower retention limits refuse new values and growth until enough is released.
Json::Value resources_json(Context& C, const Json::Value& request) {
    if (request.isMember("limits")) {
        const Json::Value& limits = request["limits"];
        if (!limits.isObject())
            invalid("limits must be an object with classes, operators, bytes, piece_count or piece_bytes.");
        Retention changed = C.retention;
        PieceCache cache = C.piece_cache;
        for (const std::string& name : limits.getMemberNames()) {
            const size_t value = json_size(limits[name], "A retention limit");
            if (name == "classes") changed.classes = value;
            else if (name == "operators") changed.operators = value;
            else if (name == "bytes") changed.bytes = value;
            else if (name == "piece_count") cache.count = value;
            else if (name == "piece_bytes") cache.bytes = value;
            else invalid("Unknown retention limit " + name +
                         "; the limits are classes, operators, bytes, piece_count and piece_bytes.");
        }
        C.retention.classes = changed.classes;
        C.retention.operators = changed.operators;
        C.retention.bytes = changed.bytes;
        C.piece_cache.count = cache.count;
        C.piece_cache.bytes = cache.bytes;
        C.trim_pieces();
    }
    Json::Value out;
    out["classes"] = C.classes.report();
    out["classes"]["temporaries_released"] = static_cast<Json::UInt64>(C.temporaries_released);
    out["operators"] = C.operators.report();
    size_t ranked = 0, rank_cache_bytes = 0;
    C.operators.each([&](const Operator& op) {
        if (!op.rank) return;
        ++ranked;
        rank_cache_bytes += rank_bytes(*op.rank);
    });
    out["operators"]["rank_caches"]["count"] = static_cast<Json::UInt64>(ranked);
    out["operators"]["rank_caches"]["bytes"] = static_cast<Json::UInt64>(rank_cache_bytes);
    out["operators"]["rank_caches"]["refused"] = static_cast<Json::UInt64>(C.rank_refusals);
    out["retained_bytes"] = static_cast<Json::UInt64>(C.retention.used);
    out["byte_limit"] = static_cast<Json::UInt64>(C.retention.bytes);
    size_t monomials = 0;
    for (const auto& entry : C.pieces) monomials += entry.second.monomials.size();
    out["pieces"]["count"] = static_cast<Json::UInt64>(C.pieces.size());
    out["pieces"]["monomials"] = static_cast<Json::UInt64>(monomials);
    out["pieces"]["bytes"] = static_cast<Json::UInt64>(C.piece_cache.used);
    out["pieces"]["count_limit"] = static_cast<Json::UInt64>(C.piece_cache.count);
    out["pieces"]["byte_limit"] = static_cast<Json::UInt64>(C.piece_cache.bytes);
    out["pieces"]["evicted"] = static_cast<Json::UInt64>(C.piece_cache.evicted);
    out["pieces"]["empty_not_kept"] = static_cast<Json::UInt64>(C.piece_cache.empty);
    out["byte_estimate"] = "Estimated bytes of the retained structures and their arrays. Allocator overhead and the "
                           "transient FLINT and device memory of a running call are not counted, so the byte "
                           "limits bound retained results, not process memory.";
    out["contexts"]["open"] = static_cast<Json::UInt64>(contexts().open());
    out["contexts"]["live"] = static_cast<Json::UInt64>(live_contexts.load());
    out["contexts"]["calls"] = static_cast<Json::UInt64>(calls_in_flight.load());
    return out;
}

// {"class_ids": [ids], "operator_ids": [ids]}. With the context lock held,
// every id must have been issued; a queued release is only checked for its form.
std::vector<std::pair<bool, size_t>> release_ids(Context* C, const Json::Value& request) {
    if (!request.isObject()) invalid("A release lists class_ids and operator_ids.");
    std::vector<std::pair<bool, size_t>> ids;
    for (const char* kind : {"class_ids", "operator_ids"}) {
        const Json::Value& list = request[kind];
        if (list.isNull()) continue;
        if (!list.isArray()) invalid(std::string(kind) + " must be an array of ids.");
        const bool op = kind[0] == 'o';
        for (const auto& item : list) {
            const size_t id = json_size(item, "An id");
            if (C && id >= (op ? C->operators.size() : C->classes.size()))
                invalid(std::string("Unknown ") + (op ? "operator" : "class") + " id " + std::to_string(id) + ".");
            ids.emplace_back(op, id);
        }
    }
    return ids;
}

// {"action": "release", ...}: return one reference per listed id. Every id is
// checked before any is released.
Json::Value release_json(Context& C, const Json::Value& request) {
    const auto ids = release_ids(&C, request);
    Json::Value out;
    for (const char* kind : {"classes", "operators"})
        for (const char* what : {"destroyed", "referenced", "absent"}) out[kind][what] = Json::Value(Json::arrayValue);
    for (const auto& [op, id] : ids) {
        const int r = op ? C.operators.release(id) : C.classes.release(id);
        out[op ? "operators" : "classes"][r > 0 ? "destroyed" : r == 0 ? "referenced" : "absent"].append(
            static_cast<Json::UInt64>(id));
    }
    out["resources"] = resources_json(C, Json::Value(Json::objectValue));
    return out;
}

// Queue releases without the context lock; the next call applies them.
int defer_release(Context& C, const Json::Value& request) {
    const auto ids = release_ids(nullptr, request);
    std::lock_guard<std::mutex> hold(C.pending_lock);
    C.pending.insert(C.pending.end(), ids.begin(), ids.end());
    return static_cast<int>(ids.size());
}

void apply_pending(Context& C) {
    std::vector<std::pair<bool, size_t>> work;
    {
        std::lock_guard<std::mutex> hold(C.pending_lock);
        work.swap(C.pending);
    }
    for (const auto& [op, id] : work) {
        if (op) C.operators.release(id);
        else C.classes.release(id);
    }
}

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

// The reply for the class of degree k whose normal form is representative, with
// the given coordinates in the standard monomial basis of that degree.
Json::Value element_record(Context& C, long k, const std::string& dimension, const Sparse& coordinates,
                           const QP& representative) {
    Json::Value out;
    out["degree"] = static_cast<Json::Int64>(k);
    out["dimension"] = dimension;
    out["coordinates"] = sparse_json(coordinates);
    out["representative"] = write_row(representative);
    out["zero"] = representative.zero();
    out["hodge_type"] = C.hodge_type(k);
    if (C.smooth && k == C.socle()) out["socle_coefficient"] = C.socle_coefficient(representative).str();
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
            if (__builtin_add_overflow(total_degree, k, &total_degree)) throw Limit("The degree of the product is out of range.");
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
    Json::Value out = element_record(C, k, C.piece_dimension(k), coordinates, representative);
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
    // The target was formed as source + degree without overflow, so this difference is exact.
    out["multiplier_degree"] = static_cast<Json::Int64>(op.target - op.source);
    out["basis_order"] = BASIS_ORDER;
    out["source_type"] = C.hodge_type(op.source);
    out["target_type"] = C.hodge_type(op.target);
    return out;
}

size_t operator_id(Context& C, const Json::Value& request) {
    const size_t id = json_size(request["operator"], "operator");
    if (id >= C.operators.size()) invalid("Unknown operator.");
    C.operators[id];  // a released operator is refused
    return id;
}

Operator& operator_at(Context& C, const Json::Value& request) { return C.operators[operator_id(C, request)]; }

// Cache a checked rank candidate on operator id. Its estimated growth is
// admitted against the retained byte limit before it replaces the operator's
// earlier data; a refusal keeps that data and the accounting unchanged.
void keep_rank(Context& C, size_t id, std::unique_ptr<RankData>& candidate) {
    Operator& op = C.operators[id];
    const size_t size = retained_bytes(op) - (op.rank ? rank_bytes(*op.rank) : 0) + rank_bytes(*candidate);
    try {
        C.operators.grow(id, size, "rank cache", [&]() noexcept { op.rank = std::move(candidate); });
    } catch (const OverBudget&) {
        ++C.rank_refusals;
        throw;
    }
}

// Refuse before an analysis when even the smallest growth it can cause, extra
// bytes, could not be cached.
void reserve_rank(Context& C, size_t id, size_t extra) {
    try {
        C.operators.require_room(id, extra, "rank cache");
    } catch (const OverBudget&) {
        ++C.rank_refusals;
        throw;
    }
}

// The polynomial sum_i v_i m_i for the standard monomials m_i of a piece.
// It is its own normal form, since the standard monomials are a basis of the quotient.
QP combination(const Space& S, const Piece& P, const Sparse& v) {
    QP f(S);
    for (const auto& [i, q] : v) fmpq_mpoly_push_term_fmpq_ui(f.p, q.v, P.monomials[i].data(), S.ctx);
    canonical(f);
    return f;
}

// With kernel, the reply lists the checked kernel vectors and their classes;
// with elements, each class also comes as an element record that a caller can
// wrap without another request. limit bounds the nonzero kernel coordinates exported.
Json::Value rank_json(Context& C, size_t id, bool kernel, bool certificate, bool elements = false,
                      size_t limit = 1000000) {
    Operator& op = C.operators[id];
    // A rank is cached only after its certificate checks: a failed or expired
    // verification leaves the previous state, so a later request recomputes it.
    // The cache is kept only within the retained byte limit (keep_rank).
    if (!op.rank) {
        reserve_rank(C, id, sizeof(RankData));
        auto candidate = std::make_unique<RankData>(analyze(op.matrix, false));
        if (!verify_rank(op.matrix, *candidate).empty()) internal("A computed rank certificate failed its check.");
        keep_rank(C, id, candidate);
    }
    if (kernel && op.rank->coefficients.size() != op.rank->rank) {
        // The kernel needs the exact echelon form, which adds a row for each pivot to the cache.
        reserve_rank(C, id, 1);
        auto candidate = std::make_unique<RankData>(analyze(op.matrix, true));
        if (!verify_rank(op.matrix, *candidate).empty()) internal("A computed rank certificate failed its check.");
        keep_rank(C, id, candidate);
    }
    Json::Value out;
    out["rank"] = static_cast<Json::UInt64>(op.rank->rank);
    out["nullity"] = static_cast<Json::UInt64>(op.matrix.cols - op.rank->rank);
    out["evidence"] = "exact_certificate_verified";
    out["pivot_columns"] = indices_json(op.rank->pivots);
    if (kernel) {
        const std::vector<Sparse> K = kernel_of(op.matrix, *op.rank);
        if (!verify_kernel(op.matrix, *op.rank, K).empty()) internal("A computed kernel failed its check.");
        size_t entries = 0;
        for (const Sparse& v : K) entries += v.size();
        if (entries > limit)
            throw Limit("The kernel has " + std::to_string(K.size()) + " vectors with " + std::to_string(entries) +
                        " nonzero coordinates, above the export limit " + std::to_string(limit) + ".");
        Json::Value vectors(Json::arrayValue), representatives(Json::arrayValue), records(Json::arrayValue);
        const Piece& source = C.piece(op.source);
        const std::string dimension = C.piece_dimension(op.source);
        for (size_t i = 0; i < K.size(); ++i) {
            const QP representative = combination(*C.space, source, K[i]);
            vectors.append(sparse_json(K[i]));
            representatives.append(write_row(representative));
            if (!elements) continue;
            Json::Value record = element_record(C, op.source, dimension, K[i], representative);
            Json::Value provenance;
            provenance["kind"] = "operator_kernel";
            provenance["index"] = static_cast<Json::UInt64>(i);
            provenance["multiplier"] = write_row(op.factor);
            provenance["multiplier_degree"] = static_cast<Json::Int64>(op.target - op.source);
            provenance["source_degree"] = static_cast<Json::Int64>(op.source);
            provenance["target_degree"] = static_cast<Json::Int64>(op.target);
            provenance["evidence"] = "exact_certificate_verified";
            record["provenance"] = provenance;
            records.append(record);
        }
        out["kernel"] = vectors;
        out["kernel_representatives"] = representatives;
        if (elements) out["kernel_elements"] = records;
        if (certificate) {
            Json::Value c;
            c["kind"] = "matrix-kernel";
            c["version"] = CERTIFICATE_VERSION;
            c["field"] = FIELD;
            c["claim"] = KERNEL_CLAIM;
            c["rank_certificate"] = rank_certificate(op.matrix, *op.rank);
            c["kernel"] = vectors;
            out["certificate"] = c;
        }
    } else if (certificate) {
        out["certificate"] = rank_certificate(op.matrix, *op.rank);
    }
    return out;
}

// When an action ends, by a reply or an exception, nothing refers to a graded
// piece any more, so the piece cache is trimmed to its limits then.
struct PieceTrim {
    Context& C;
    ~PieceTrim() { C.trim_pieces(); }
};

Json::Value call(Context& C, const Json::Value& request) {
    const PieceTrim trim{C};
    const std::string action = request.get("action", "").asString();
    if (action == "summary") return C.summary();
    if (action == "resources") return resources_json(C, request);
    if (action == "release") return release_json(C, request);
    // Refuse a new operator before building it when a retention limit is reached;
    // make_class refuses a new class the same way.
    if (action == "multiplication") C.operators.admit();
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
        Operator& op = C.multiplication(factor, static_cast<long>(request["source_degree"].asInt64()),
                                        request.get("degree", Json::Value()));
        return operator_json(C, C.operators.size() - 1, op);
    }
    if (action == "operator_rank") {
        const size_t id = operator_id(C, request);
        const size_t limit = request.isMember("limit") ? json_size(request["limit"], "limit") : 1000000;
        return rank_json(C, id, request.get("kernel", false).asBool(), request.get("certificate", false).asBool(),
                         request.get("elements", false).asBool(), limit);
    }
    if (action == "operator_matrix") return matrix_export(operator_at(C, request).matrix, request);
    // Classes named by {"id": k} are borrowed. Every other class that an action
    // constructs belongs to it (Temporaries): a class reply publishes the class
    // it returns, and the rest are released when the action ends.
    if (action == "class") {
        Temporaries made(C.classes, C.temporaries_released);
        const size_t id = C.make_class(request["spec"], made);
        Json::Value out = C.class_json(id, request.get("polynomials", true).asBool());
        // The reply hands out one reference: the new class's own, or one more to a borrowed class.
        if (made.owns(id)) made.publish(id);
        else C.classes.retain(id);
        return out;
    }
    if (action == "intersection") {
        Temporaries made(C.classes, C.temporaries_released);
        const size_t a = C.make_class(request["left"], made);
        const size_t b = C.make_class(request["right"], made);
        return C.intersection(a, b, request.get("certificate", false).asBool());
    }
    if (action == "relations") {
        const Json::Value& list = request["classes"];
        if (!list.isArray() || list.empty()) invalid("relations needs a nonempty list of classes.");
        Temporaries made(C.classes, C.temporaries_released);
        std::vector<size_t> ids;
        for (const auto& spec : list) ids.push_back(C.make_class(spec, made));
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
//
// A check reads the certificate's metadata and structure (see the schema
// above), then its stated identity. Intersection and relation certificates
// prove an identity between the classes that Theorem 1.1 of [Vil] assigns to
// cycles. The theorem's premises are the smoothness of X and, for each cycle,
// its decomposition of F, that it is a complete intersection and that it is
// reduced. The decomposition is rechecked with the identity. The others are
// "declared" when the certificate states them for the same subject, field and
// convention, and "assumed" otherwise: an evidence, status or similar label is
// never read. The geometric mode rechecks them natively, as a context does
// before it creates a class ("checked" or "failed"). A claim is established
// only when its identity holds and every premise was checked.

// A cycle named by a certificate: a JSON pointer to its class specification.
struct CycleRef {
    std::string subject;
    Json::Value applies_to;
    const Json::Value* cycle;  // the {"equations", "cofactors"} object inside the certificate
};

struct Scope {
    std::vector<std::string> checks;  // the checks that passed, in order
    std::vector<CycleRef> cycles;
    bool premises = false;            // the claim rests on the premises of Theorem 1.1
};

QP class_raw(const QP& F, long d, const Json::Value& spec, Q& degree, const std::string& path,
             const Json::Value& applies_to, Scope& scope) {
    const Space& S = *F.S;
    const std::string kind = spec_kind(spec, false);
    if (kind == "polarization") {
        degree = Q(d);
        return QP(S);
    }
    if (kind == "cycle") {
        CycleData cycle = cycle_data(F, d, spec["cycle"]);
        scope.cycles.push_back({path, applies_to, &spec["cycle"]});
        degree = cycle.degree;
        return std::move(cycle.determinant);
    }
    QP raw(S);
    degree = Q();
    const Json::Value& terms = spec["combination"];
    for (Json::ArrayIndex k = 0; k < terms.size(); ++k) {
        const Q c = json_q(terms[k][0]);
        Q part;
        const std::string below = path + "/combination/" + std::to_string(k) + "/1";
        raw = raw + scaled(class_raw(F, d, terms[k][1], part, below, applies_to, scope), c);
        fmpq_mul(part.v, part.v, c.v);
        fmpq_add(degree.v, degree.v, part.v);
    }
    return raw;
}

const char* claim_of(const std::string& kind) {
    if (kind == "matrix-rank") return RANK_CLAIM;
    if (kind == "matrix-kernel") return KERNEL_CLAIM;
    if (kind == "jacobian-membership") return MEMBERSHIP_CLAIM;
    if (kind == "intersection-number") return INTERSECTION_CLAIM;
    if (kind == "class-relation") return RELATION_CLAIM;
    return nullptr;
}

// The structure and the identity of a certificate; "" when both check.
std::string check_certificate(const Json::Value& c, Scope& scope) {
    if (!c.isObject()) invalid("A certificate must be an object.");
    if (!c["kind"].isString() || !claim_of(c["kind"].asString()))
        invalid("A certificate names its kind: matrix-rank, matrix-kernel, jacobian-membership, intersection-number "
                "or class-relation.");
    const std::string kind = c["kind"].asString();
    const std::string what = "The " + kind + " certificate";
    if (kind == "matrix-rank") {
        schema_rank(c, what);
        scope.checks.push_back("structure");
        const Matrix A = read_matrix(c["matrix"]);
        const std::string reason = verify_rank(A, read_rank_certificate(c, A));
        if (reason.empty()) scope.checks.insert(scope.checks.end(), {"rank_upper_bound", "rank_lower_bound"});
        return reason;
    }
    if (kind == "matrix-kernel") {
        // The field of a kernel certificate is that of its rank certificate; an
        // outer field, absent from records written before it existed, must agree.
        schema_header(c, "matrix-kernel", KERNEL_CLAIM, false, what);
        schema_keys(c, {"kind", "version", "rank_certificate", "kernel"}, {"field", "claim"}, true, what);
        const Json::Value& rc = c["rank_certificate"];
        schema_rank(rc, "The nested rank certificate");
        const size_t cols = rc["matrix"]["columns"].asUInt64();
        if (!c["kernel"].isArray()) invalid(what + " lists its vectors as an array.");
        for (const auto& v : c["kernel"]) schema_sparse(v, cols, "A kernel vector");
        scope.checks.push_back("structure");
        const Matrix A = read_matrix(rc["matrix"]);
        std::vector<Sparse> K;
        for (const auto& v : c["kernel"]) K.push_back(read_sparse(v, A.cols));
        const std::string reason = verify_kernel(A, read_rank_certificate(rc, A), K);
        if (reason.empty())
            scope.checks.insert(scope.checks.end(), {"rank_upper_bound", "rank_lower_bound", "kernel_annihilation",
                                                     "kernel_independence", "kernel_dimension"});
        return reason;
    }
    const bool membership = kind == "jacobian-membership", intersection = kind == "intersection-number";
    schema_header(c, kind.c_str(), claim_of(kind), true, what);
    if (membership)
        schema_keys(c, {"kind", "version", "field", "variables", "hypersurface", "target", "cofactors"}, {"claim"}, true,
                    what);
    else if (intersection)
        schema_keys(c, {"kind", "version", "field", "convention", "variables", "hypersurface", "left", "right",
                        "socle_coefficient", "value", "cofactors"}, {"claim", "hypotheses"}, true, what);
    else
        schema_keys(c, {"kind", "version", "field", "convention", "variables", "hypersurface", "classes", "coefficients",
                        "cofactors"}, {"claim", "hypotheses"}, true, what);
    if (!membership) {
        if (!c["convention"].isString() || c["convention"].asString() != CONVENTION)
            invalid(what + " uses a different class convention; this verifier reads " + CONVENTION + ".");
        if (c.isMember("hypotheses")) {
            if (!c["hypotheses"].isArray()) invalid(what + ": hypotheses must be an array of objects.");
            for (const auto& h : c["hypotheses"])
                if (!h.isObject()) invalid(what + ": hypotheses must be an array of objects.");
        }
    }
    const Json::Value& variables = c["variables"];
    if (!json_integer(variables) || !variables.isInt() || variables.asInt() < 2 || variables.asInt() > MAX_VARIABLES)
        invalid(what + " gives the number of coordinates as an integer from 2 to " + std::to_string(MAX_VARIABLES) + ".");
    const int N = variables.asInt();
    // Classes of middle dimensional cycles exist under this convention only for
    // even n = N - 2. This holds for polarizations and combinations too, and is
    // decided before any class specification is read.
    if (!membership && N % 2)
        invalid(what + " concerns classes of middle dimensional cycles, which " + CONVENTION +
                " defines only on an even dimensional hypersurface; " + std::to_string(N) +
                " coordinates give the odd dimension " + std::to_string(N - 2) + ".");
    if (!membership) scope.checks.push_back("even_dimension");
    Space S(N);
    const QP F = json_row(S, c["hypersurface"], "hypersurface");
    const long d = homogeneous_degree(F);
    if (d < 2) invalid("The certificate hypersurface must be homogeneous of degree at least two.");
    const std::vector<QP> cofactors = read_rows(S, c["cofactors"], "cofactors");
    if (cofactors.size() != static_cast<size_t>(N)) invalid(what + " gives one cofactor per coordinate.");
    if (membership) {
        const QP target = json_row(S, c["target"], "target");
        scope.checks.push_back("structure");
        const std::string reason = verify_membership(F, target, cofactors);
        if (reason.empty()) scope.checks.push_back("membership_identity");
        return reason;
    }
    scope.premises = true;
    if (intersection) {
        if (!schema_rational(c["socle_coefficient"]) || !schema_rational(c["value"]))
            invalid(what + ": socle_coefficient and value are rational numbers written as strings.");
        Q da, db;
        const QP a = class_raw(F, d, c["left"], da, "/left", "left", scope);
        const QP b = class_raw(F, d, c["right"], db, "/right", "right", scope);
        const Q cH = json_q(c["socle_coefficient"]);
        const Q claimed = json_q(c["value"]);
        scope.checks.insert(scope.checks.end(), {"structure", "decomposition", "determinants"});
        const QP target = a * b - scaled(determinant_of(S, hessian_rows(F)), cH);
        scope.checks.push_back("hessian_determinant");
        const std::string reason = verify_membership(F, target, cofactors);
        if (!reason.empty()) return reason;
        scope.checks.push_back("membership_identity");
        Q value, t;
        fmpq_mul(value.v, da.v, db.v);
        Z power;
        fmpz_set_si(&power.v, d - 1);
        fmpz_pow_ui(&power.v, &power.v, static_cast<ulong>(S.n));
        fmpq_mul_fmpz(t.v, cH.v, &power.v);
        fmpq_sub(value.v, value.v, t.v);
        divide_by(value, value, d);
        if (!fmpq_equal(value.v, claimed.v)) return "The stated value does not follow from the socle coefficient.";
        scope.checks.push_back("intersection_formula");
        return "";
    }
    const Json::Value& specs = c["classes"];
    const Json::Value& coefficients = c["coefficients"];
    if (!specs.isArray() || specs.empty() || !coefficients.isArray() || specs.size() != coefficients.size())
        invalid("A relation certificate lists one coefficient per class.");
    for (const auto& x : coefficients)
        if (!schema_rational(x)) invalid(what + ": a coefficient is a rational number written as a string.");
    QP sum(S);
    Q degree;
    for (Json::ArrayIndex j = 0; j < specs.size(); ++j) {
        Q part;
        const Q cj = json_q(coefficients[j]);
        sum = sum + scaled(class_raw(F, d, specs[j], part, "/classes/" + std::to_string(j), static_cast<Json::UInt64>(j),
                                     scope), cj);
        fmpq_mul(part.v, part.v, cj.v);
        fmpq_add(degree.v, degree.v, part.v);
    }
    scope.checks.insert(scope.checks.end(), {"structure", "decomposition", "determinants"});
    if (!degree.zero()) return "The combination has nonzero degree, so its ambient part does not vanish.";
    scope.checks.push_back("relation_degree");
    const std::string reason = verify_membership(F, sum, cofactors);
    if (reason.empty()) scope.checks.push_back("membership_identity");
    return reason;
}

// Whether the certificate states this premise for this subject, field and convention.
bool declared(const Json::Value& c, const std::string& claim, const std::string& subject) {
    if (!c.isMember("hypotheses")) return false;
    for (const auto& h : c["hypotheses"])
        if (h["claim"].isString() && h["claim"].asString() == claim && h["subject"].isString() &&
            h["subject"].asString() == subject && h["field"].isString() && h["field"].asString() == FIELD &&
            h["convention"].isString() && h["convention"].asString() == CONVENTION && h["value"].isBool() &&
            h["value"].asBool())
            return true;
    return false;
}

Json::Value premise(const Json::Value& c, const std::string& claim, const std::string& subject,
                    const Json::Value& applies_to) {
    Json::Value h;
    h["claim"] = claim;
    h["subject"] = subject;
    h["applies_to"] = applies_to;
    h["field"] = FIELD;
    h["convention"] = CONVENTION;
    h["status"] = declared(c, claim, subject) ? "declared" : "assumed";
    return h;
}

void settle(Json::Value& h, bool holds, const std::string& reason) {
    h["status"] = holds ? "checked" : "failed";
    if (!holds) h["reason"] = reason;
}

// Recheck the premises of a valid certificate natively: X is prepared as a
// context prepares it, and each cycle is tested as make_class tests it.
void check_premises(const Json::Value& c, const Scope& scope, Json::Value& hypotheses, std::vector<std::string>& checks) {
    Json::Value request;
    request["variables"] = c["variables"];
    request["polynomial"] = c["hypersurface"];
    Context X(request);
    // The verification's deadline is checked after preparing X and before the
    // Gröbner bases of each cycle. Only an unsupported premise is a failed
    // premise; an expired deadline or a size limit leaves the check without a verdict.
    checkpoint();
    for (size_t k = 0; k < scope.cycles.size(); ++k) {
        Json::Value& ci = hypotheses[static_cast<Json::ArrayIndex>(3 * k)];
        Json::Value& reduced = hypotheses[static_cast<Json::ArrayIndex>(3 * k + 1)];
        const CycleData cycle = cycle_data(X.F, X.d, *scope.cycles[k].cycle);
        Json::Value found(Json::arrayValue);
        try {
            checkpoint();
            X.check_complete_intersection(cycle, found);
            settle(ci, true, "");
            settle(reduced, true, "");
        } catch (const Failure& f) {
            if (f.code != "unsupported") throw;
            const bool intersection = !found.empty() && found[0]["claim"].asString() == "complete_intersection";
            settle(intersection ? reduced : ci, false, f.what());
            if (intersection) settle(ci, true, "");
        }
    }
    settle(hypotheses[hypotheses.size() - 1], X.smooth,
           "The Jacobian ideal has a zero locus of projective dimension " + std::to_string(X.singular_dimension) +
           ", so the hypersurface is singular.");
    checks.insert(checks.end(), {"smoothness", "complete_intersection", "reducedness"});
}

// The verdict on a certificate and the scope of what it established.
Json::Value verify(const Json::Value& c, bool geometric) {
    Scope scope;
    std::string reason;
    try {
        reason = check_certificate(c, scope);
    } catch (const Failure& f) {
        if (f.code != "invalid_input" && f.code != "unsupported") throw;
        reason = f.what();
    } catch (const Json::Exception& e) {
        reason = std::string("The certificate is malformed: ") + e.what();
    }
    const bool valid = reason.empty();
    const std::string kind = c.isObject() && c["kind"].isString() ? c["kind"].asString() : "";
    // The premises in a fixed order: per cycle its complete intersection,
    // reducedness and decomposition, then the smoothness of X.
    Json::Value hypotheses(Json::arrayValue);
    if (valid && scope.premises) {
        for (const CycleRef& z : scope.cycles) {
            hypotheses.append(premise(c, "complete_intersection", z.subject, z.applies_to));
            hypotheses.append(premise(c, "reduced", z.subject, z.applies_to));
            Json::Value decomposition = premise(c, "decomposition", z.subject, z.applies_to);
            decomposition["status"] = "checked";
            hypotheses.append(decomposition);
        }
        hypotheses.append(premise(c, "projective_hypersurface_smooth", HYPERSURFACE_SUBJECT, "hypersurface"));
        if (geometric) check_premises(c, scope, hypotheses, scope.checks);
    }
    bool failed = false, checked = true;
    for (const auto& h : hypotheses) {
        failed = failed || h["status"].asString() == "failed";
        checked = checked && h["status"].asString() == "checked";
    }
    const char* status = !valid ? "invalid" : failed ? "premise_failed" : checked ? "established" : "conditional";
    Json::Value out;
    out["valid"] = valid;
    out["kind"] = kind;
    if (!valid) out["reason"] = reason;
    out["status"] = status;
    out["established"] = valid && checked && !failed;
    Json::Value scope_json;
    scope_json["version"] = 1;
    scope_json["mode"] = geometric ? "geometric" : "conditional";
    scope_json["field"] = FIELD;
    const char* claim = claim_of(kind);
    scope_json["claim"] = claim ? Json::Value(claim) : Json::Value();
    scope_json["convention"] = kind == "intersection-number" || kind == "class-relation" ? Json::Value(CONVENTION)
                                                                                         : Json::Value();
    Json::Value checks(Json::arrayValue);
    for (const std::string& step : scope.checks) checks.append(step);
    scope_json["checks"] = checks;
    Json::Value ignored(Json::arrayValue);
    if (c.isObject() && c.isMember("extensions")) ignored.append("extensions");
    scope_json["ignored"] = ignored;
    out["scope"] = scope_json;
    out["hypotheses"] = hypotheses;
    return out;
}

// {"certificate": c, "mode"?: "conditional" | "geometric"}.
Json::Value verify_request(const Json::Value& request) {
    if (!request.isObject()) invalid("A verification request must be an object.");
    bool geometric = false;
    if (request.isMember("mode")) {
        const Json::Value& mode = request["mode"];
        if (!mode.isString() || (mode.asString() != "conditional" && mode.asString() != "geometric"))
            invalid("The verification mode must be conditional or geometric.");
        geometric = mode.asString() == "geometric";
    }
    return verify(request["certificate"], geometric);
}

// ---------------------------------------------------------------------------
// The C interface. Replies are JSON {"result": ...} or {"error": {code, message}}.
// No exception leaves an entry point. A reply is owned by the library and stays
// valid until the next call, experiment or verification on the same thread; the
// error text of a failed open stays valid until the next open on that thread.
// Callers copy them at once (the Python binding receives them as bytes).

thread_local std::string reply_text;
thread_local std::string error_text;
thread_local bool error_unwritten = false;
constexpr const char* UNWRITABLE =
    "{\"error\":{\"code\":\"resource_exhausted\",\"message\":\"The native reply could not be written.\"}}";

Json::Value parse(const char* input) {
    Json::Value request;
    Json::CharReaderBuilder reader;
    std::istringstream stream(input ? input : "");
    std::string error;
    if (!Json::parseFromStream(reader, stream, &request, &error)) invalid("Invalid JSON request: " + error);
    return request;
}

// The reply text. It never throws, so no exception reaches the C interface: a
// reply that cannot be written becomes a fixed error, or an empty string if
// even that cannot be allocated.
std::string text(const Json::Value& value) noexcept {
    try {
        Json::StreamWriterBuilder writer;
        writer["indentation"] = "";
        return Json::writeString(writer, value);
    } catch (...) {
        try {
            return R"({"error":{"code":"resource_exhausted","message":"The reply could not be written."}})";
        } catch (...) {
            return std::string();
        }
    }
}

Json::Value error_json(const std::string& code, const std::string& message) {
    Json::Value e;
    e["error"]["code"] = code;
    e["error"]["message"] = message;
    return e;
}

// The machine-readable cause of an expired time budget: error.details.reason.
// Batch control and replay read this field, never the message.
constexpr const char* DEADLINE = "deadline";
// A longer budget is no limit in practice; it is capped so that the deadline stays representable.
constexpr double LONGEST_BUDGET = 1e9;

bool deadline_error(const Json::Value& reply) {
    if (!reply.isObject() || !reply["error"].isObject()) return false;
    const Json::Value& details = reply["error"]["details"];
    return details.isObject() && details["reason"].isString() && details["reason"].asString() == DEADLINE;
}

Json::Value deadline_json(const Expired& e) {
    std::string message = e.what();
    {
        DeadlineFaults& c = deadline_faults();
        std::lock_guard<std::mutex> hold(c.lock);
        if (!c.message.empty()) message = c.message;  // set only by the testing hook
    }
    Json::Value out = error_json("resource_exhausted", message);
    out["error"]["details"]["reason"] = DEADLINE;
    return out;
}

template<class Work>
Json::Value answer(const Json::Value& request, Work&& work) {
    try {
        std::unique_ptr<DeadlineScope> scope;
        if (request.isObject() && request.isMember("seconds")) {
            const Json::Value& seconds = request["seconds"];
            if (!seconds.isNumeric() || !(seconds.asDouble() > 0)) invalid("seconds must be a positive number.");
            const auto at = std::chrono::steady_clock::now() +
                            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(std::min(seconds.asDouble(), LONGEST_BUDGET)));
            scope = std::make_unique<DeadlineScope>(at);
        }
        Json::Value out;
        out["result"] = work();
        return out;
    } catch (const Failure& f) {
        return error_json(f.code, f.what());
    } catch (const Expired& e) {
        return deadline_json(e);
    } catch (const OverBudget& e) {
        Json::Value out = error_json("resource_exhausted", e.what());
        out["error"]["details"] = e.details;
        return out;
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

// Every exception of the work becomes {"error": {code, message}}; a refused
// budget adds its "details". Nothing escapes: when even the error reply cannot
// be built, the reply is null.
template<class Work>
Json::Value guarded(const Json::Value& request, Work&& work) noexcept {
    try {
        return answer(request, std::forward<Work>(work));
    } catch (...) {
        try {
            return error_json("resource_exhausted", "The error reply could not be built.");
        } catch (...) {
            return Json::Value();
        }
    }
}

// One step on a prepared context: a call through atlas_jacobian_call or a
// step of an experiment. A request with "context_deadline": true runs under
// the deadline of the request that opened the context, so the preparation and
// the later steps of one experiment share one allowance; a context opened
// without "seconds" has none. An inner deadline, such as the "seconds" of the
// call itself, still applies when it is earlier.
Json::Value run_step(Context& C, const Json::Value& request) {
    std::optional<DeadlineScope> shared;
    if (request.isObject() && request.isMember("context_deadline")) {
        if (!request["context_deadline"].isBool()) invalid("context_deadline must be true or false.");
        if (request["context_deadline"].asBool() && C.deadline) shared.emplace(*C.deadline);
    }
    const StepScope step(request.isObject() && request["action"].isString() ? request["action"].asString() : "");
    step.start();
    return call(C, request);
}

}  // namespace
}  // namespace atlas::jacobian

using namespace atlas::jacobian;

// Helpers of the entry points below.
namespace {

const char* reply_with(const Json::Value& reply) noexcept {
    try {
        reply_text = text(reply);
        return reply_text.c_str();
    } catch (...) {
        return UNWRITABLE;
    }
}

void error_with(const Json::Value& reply) noexcept {
    try {
        error_text = text(reply);
        error_unwritten = false;
    } catch (...) {
        error_unwritten = true;
    }
}

// A call admitted on an open context: a strong reference, counted until the
// call returns. Admission never dereferences the handle.
class Admitted {
public:
    explicit Admitted(const void* handle) {
        using Lookup = atlas::HandleRegistry<Context>::Lookup;
        Lookup why = Lookup::found;
        context_ = contexts().acquire(handle, &why);
        if (!context_)
            throw Failure("invalid_handle", why == Lookup::null         ? "No Jacobian ring context was given."
                                            : why == Lookup::wrong_kind ? "The handle does not name a Jacobian ring context."
                                                                        : "The Jacobian ring context is closed or was never opened.");
        ++calls_in_flight;
    }
    ~Admitted() {
        if (!context_) return;
        context_.reset();  // a closed context is destroyed here, by its last admitted call
        --calls_in_flight;
    }
    Admitted(const Admitted&) = delete;
    Admitted& operator=(const Admitted&) = delete;
    Context& operator*() const { return *context_; }

private:
    std::shared_ptr<Context> context_;
};

}  // namespace

extern "C" {

// Prepare a context from {"variables": N, "polynomial": row, "seconds"?} and
// return its handle, an opaque token. Returns null with atlas_jacobian_error()
// describing the failure.
void* atlas_jacobian_open(const char* input) noexcept {
    try {
        Json::Value request;
        const Json::Value reply = guarded(Json::Value(), [&]() -> Json::Value {
            request = parse(input);
            return Json::Value();
        });
        if (reply.isMember("error")) {
            error_with(reply);
            return nullptr;
        }
        void* handle = nullptr;
        const Json::Value made = guarded(request, [&]() -> Json::Value {
            auto context = std::make_shared<Context>(request);
            // The deadline of this request stays with the context for the calls that share its allowance.
            if (atlas::thread_deadline().active) context->deadline = atlas::thread_deadline().at;
            handle = contexts().add(std::move(context));
            return Json::Value();
        });
        if (made.isMember("error")) {
            error_with(made);
            return nullptr;
        }
        return handle;
    } catch (...) {
        error_unwritten = true;
        return nullptr;
    }
}

const char* atlas_jacobian_error() noexcept { return error_unwritten ? UNWRITABLE : error_text.c_str(); }

// One action on an open context. A null, foreign, wrong-kind or closed handle
// gives the error code invalid_handle. Calls on one context run one at a time;
// queued releases are applied first.
const char* atlas_jacobian_call(void* handle, const char* input) noexcept {
    try {
        std::unique_ptr<Admitted> admitted;
        Json::Value request;
        Json::Value reply = guarded(Json::Value(), [&]() -> Json::Value {
            admitted = std::make_unique<Admitted>(handle);
            request = parse(input);
            return Json::Value();
        });
        if (!reply.isMember("error")) {
            Context& context = **admitted;
            // The lock is taken inside guarded, so a locking error becomes an error reply;
            // the time budget starts once the lock is held.
            std::unique_lock<std::mutex> hold(context.lock, std::defer_lock);
            reply = guarded(Json::Value(), [&]() -> Json::Value {
                hold.lock();
                apply_pending(context);
                return Json::Value();
            });
            if (!reply.isMember("error")) reply = guarded(request, [&]() { return run_step(context, request); });
        }
        return reply_with(reply);
    } catch (...) {
        return UNWRITABLE;
    }
}

// Close a context. Calls already admitted finish; later calls and releases
// fail with invalid_handle, and the context with everything it retains is
// destroyed when the last admitted call returns. Closing a null, foreign,
// wrong-kind or already closed handle does nothing.
void atlas_jacobian_close(void* handle) noexcept {
    try {
        contexts().close(handle);
    } catch (...) {
    }
}

// Return references to classes or operators, {"class_ids": [ids],
// "operator_ids": [ids]}, without waiting for the context lock: a finalizer may call it from
// any thread, including one inside a call on the same context. The next call
// on the context applies the queue and ignores ids that are no longer live.
// Returns the number of ids queued, or -1 for an invalid handle or request.
int atlas_jacobian_release(void* handle, const char* input) noexcept {
    try {
        const std::shared_ptr<Context> context = contexts().acquire(handle);
        if (!context) return -1;
        return defer_release(*context, parse(input));
    } catch (...) {
        return -1;
    }
}

// A whole experiment in one call: {"variables", "polynomial", "steps": [actions], "seconds"?}.
// The context is prepared once and every step reuses it; the reply lists the
// summary and one result or error per step. "seconds" covers the preparation
// and every step together. An expired deadline, error.details.reason
// "deadline", ends the experiment: the steps after it are neither run nor listed.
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
                const Json::Value one = guarded(Json::Value(), [&]() { return run_step(context, step); });
                results.append(one);
                // Only an expired time budget stops the remaining steps; a size limit ends one step.
                if (deadline_error(one)) break;
            }
            out["steps"] = results;
            return out;
        });
    }
    return reply_with(reply);
}

// Check a certificate without the context that produced it:
// {"certificate", "mode"?, "seconds"?}. An expired budget is a resource_exhausted
// error with reason "deadline", never a verdict on the certificate.
const char* atlas_jacobian_verify(const char* input) noexcept {
    Json::Value request;
    Json::Value reply = guarded(Json::Value(), [&]() -> Json::Value {
        request = parse(input);
        return Json::Value();
    });
    if (!reply.isMember("error"))
        reply = guarded(request, [&]() {
            const StepScope step("verify");
            step.start();
            return verify_request(request);
        });
    return reply_with(reply);
}

// Test-only hooks, inert unless ATLAS_JACOBIAN_TESTING=1 is set in the
// environment; ordinary requests cannot reach them. One JSON object with any of
//   "reset": true                        restore the default budgets and disarm every fault;
//   "limits": {"dense_entries", "dense_bytes", "sparse_nonzeros", "dense_export_entries"};
//   "expire_after_dense_allocations": n  expire at the checkpoint after the n-th next dense allocation;
//   "expire_in_lift_after": n            expire at the n-th next step of building a lifting basis;
//   "guard": {"rows", "columns", "copies"?}  the dense guard's decision, without allocating;
//   "pass_deadline": {"after"?: n, "action"?: a}  the controlled clock: the active deadline passes at the
//                                        n-th next checkpoint under one (default 1), inside steps with action a;
//   "expiry_message": text               the message of a deadline error ("" restores the default).
// The reply lists the budgets, the armed faults and the dense matrices allocated and still live,
// and under "deadline" the controlled clock and the steps that started with and without a deadline.
const char* atlas_jacobian_testing(const char* input) noexcept {
    const Json::Value reply = guarded(Json::Value(), [&]() -> Json::Value {
        const char* flag = std::getenv("ATLAS_JACOBIAN_TESTING");
        if (!flag || std::strcmp(flag, "1") != 0)
            unsupported("The Jacobian ring testing hooks run only with ATLAS_JACOBIAN_TESTING=1 in the environment.");
        const Json::Value request = parse(input);
        if (!request.isObject()) invalid("A testing request must be an object.");
        Budgets& b = budgets();
        Faults& f = faults();
        const std::pair<const char*, std::atomic<size_t>*> limits[] = {
            {"dense_entries", &b.dense_entries}, {"dense_bytes", &b.dense_bytes},
            {"sparse_nonzeros", &b.sparse_nonzeros}, {"dense_export_entries", &b.dense_export}};
        if (request.get("reset", false).asBool()) {
            b.dense_entries = DENSE_ENTRY_LIMIT;
            b.dense_bytes = DENSE_BYTE_LIMIT;
            b.sparse_nonzeros = SPARSE_NONZERO_LIMIT;
            b.dense_export = DENSE_EXPORT_LIMIT;
            f.expire_after_dense = 0;
            f.expire_in_lift = 0;
            f.pending = false;
            DeadlineFaults& c = deadline_faults();
            c.pass_after = 0;
            std::lock_guard<std::mutex> hold(c.lock);
            c.action.clear();
            c.message.clear();
        }
        const Json::Value& given = request["limits"];
        if (!given.isNull()) {
            if (!given.isObject()) invalid("limits must be an object.");
            for (const std::string& name : given.getMemberNames()) {
                auto* slot = std::find_if(std::begin(limits), std::end(limits),
                                          [&](const auto& limit) { return name == limit.first; });
                if (slot == std::end(limits)) invalid("Unknown limit " + name + ".");
                *slot->second = json_size(given[name], slot->first);
            }
        }
        if (request.isMember("expire_after_dense_allocations"))
            f.expire_after_dense = static_cast<long>(json_size(request["expire_after_dense_allocations"], "A count"));
        if (request.isMember("expire_in_lift_after"))
            f.expire_in_lift = static_cast<long>(json_size(request["expire_in_lift_after"], "A count"));
        DeadlineFaults& clock = deadline_faults();
        if (request.isMember("pass_deadline")) {
            const Json::Value& p = request["pass_deadline"];
            if (!p.isObject()) invalid("pass_deadline must be an object.");
            if (p.isMember("action") && !p["action"].isString()) invalid("pass_deadline action must be a string.");
            const size_t after = p.isMember("after") ? json_size(p["after"], "after") : 1;
            std::lock_guard<std::mutex> hold(clock.lock);
            clock.action = p.get("action", "").asString();
            clock.pass_after = static_cast<long>(after);
        }
        if (request.isMember("expiry_message")) {
            if (!request["expiry_message"].isString()) invalid("expiry_message must be a string.");
            std::lock_guard<std::mutex> hold(clock.lock);
            clock.message = request["expiry_message"].asString();
        }
        Json::Value out;
        if (request.isMember("guard")) {
            const Json::Value& g = request["guard"];
            const size_t copies = g.isMember("copies") ? json_size(g["copies"], "copies") : 1;
            if (copies == 0) invalid("copies must be positive.");
            const Json::Value refusal =
                dense_refusal("guard query", json_size(g["rows"], "rows"), json_size(g["columns"], "columns"), copies);
            out["guard"]["allowed"] = refusal.isNull();
            if (!refusal.isNull()) out["guard"]["details"] = refusal;
        }
        for (const auto& [name, slot] : limits) out["limits"][name] = static_cast<Json::UInt64>(slot->load());
        out["armed"]["expire_after_dense_allocations"] = static_cast<Json::Int64>(f.expire_after_dense.load());
        out["armed"]["expire_in_lift_after"] = static_cast<Json::Int64>(f.expire_in_lift.load());
        out["armed"]["pending_expiry"] = f.pending.load();
        out["live_dense"] = static_cast<Json::Int64>(f.live_dense.load());
        out["dense_allocations"] = static_cast<Json::UInt64>(f.dense_allocations.load());
        {
            std::lock_guard<std::mutex> hold(clock.lock);
            out["deadline"]["pass_after"] = static_cast<Json::Int64>(clock.pass_after.load());
            out["deadline"]["action"] = clock.action;
            out["deadline"]["expiry_message"] = clock.message;
        }
        out["deadline"]["steps_with_deadline"] = static_cast<Json::UInt64>(clock.with_deadline.load());
        out["deadline"]["steps_without_deadline"] = static_cast<Json::UInt64>(clock.without_deadline.load());
        return out;
    });
    return reply_with(reply);
}

}
