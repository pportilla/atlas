// Relative Brieskorn reduction along a finite projection to a line.
// See resolution-algorithms.md, "A finite projection to a line".
// Here t is the geometric parameter, u the inverse derivative in
// the value of the function, T the Bernstein operator and P the
// parameter connection. The flag param selects P instead of T.
#include "bernstein_lattice.hpp"
#include "device_rational.hpp"
#include "local_io.hpp"
#include "primary_decomposition.hpp"
#include "polynomial_pullback.hpp"
#include "local_monomial.hpp"
#include <map>
#include <utility>
#include <vector>
#include <flint/fmpz_poly_q.h>
#include <flint/fmpz_poly.h>
#include <algorithm>
#include <iterator>
#include <limits>
#include <set>
#include <tuple>

namespace atlas::bernstein {
namespace {
namespace relative {
using namespace sparse_json;

struct Declined {};
constexpr int max_mu = 128;
constexpr int max_local_mu = 512;
constexpr int max_layers = 10;

struct Budget {
    size_t left;
    void spend(size_t count = 1) {
        if (count > left) throw Declined{};
        left -= count;
    }
};

Z coeff(const fmpz_poly_struct* p, int i) {
    Z c;
    if (i < p->length) fmpz_get_mpz(c.get_mpz_t(), p->coeffs + i);
    return c;
}

// Elements of Q(t). The coefficient ring used for the module
// calculations is the local ring at t = 0.
struct R {
    fmpz_poly_q_t v;
    R() { fmpz_poly_q_init(v); }
    ~R() { fmpz_poly_q_clear(v); }
    R(long i) : R() { fmpz_poly_q_set_si(v, i); }
    R(const Q& q, int k) : R() {
        fmpz_t c;
        fmpz_init(c);
        fmpz_set_mpz(c, q.get_num_mpz_t());
        fmpz_poly_set_coeff_fmpz(v->num, k, c);
        fmpz_set_mpz(c, q.get_den_mpz_t());
        fmpz_poly_set_coeff_fmpz(v->den, 0, c);
        fmpz_clear(c);
    }
    R(const R& b) : R() { fmpz_poly_q_set(v, b.v); }
    R(R&& b) noexcept : R() { fmpz_poly_q_swap(v, b.v); }
    R& operator=(R b) {
        fmpz_poly_q_swap(v, b.v);
        return *this;
    }
    explicit operator bool() const { return !fmpz_poly_q_is_zero(v); }
    int order() const {
        if (!*this) return std::numeric_limits<int>::max();
        if (fmpz_is_zero(v->den->coeffs))
            throw std::logic_error("A relative coefficient has a pole at the centre.");
        int i = 0;
        while (fmpz_is_zero(v->num->coeffs + i))
            ++i;
        return i;
    }
    int valuation() const {
        if (!*this) return std::numeric_limits<int>::max();
        int a = 0, d = 0;
        while (fmpz_is_zero(v->num->coeffs + a))
            ++a;
        while (fmpz_is_zero(v->den->coeffs + d))
            ++d;
        return a - d;
    }
    Q at_zero() const {
        if (!*this) return 0;
        const Z d = coeff(v->den, 0);
        if (!d) throw std::logic_error("A relative coefficient has no constant value.");
        return Q(coeff(v->num, 0)) / d;
    }
    R derivative() const {
        R r;
        fmpz_poly_q_derivative(r.v, v);
        return r;
    }
    R operator-() const {
        R r;
        fmpz_poly_q_neg(r.v, v);
        return r;
    }
    R& operator+=(const R& r) {
        fmpz_poly_q_add_in_place(v, r.v);
        return *this;
    }
    R& operator-=(const R& r) {
        fmpz_poly_q_sub_in_place(v, r.v);
        return *this;
    }
    friend R operator*(const R& a, const R& b) {
        R r;
        fmpz_poly_q_mul(r.v, a.v, b.v);
        return r;
    }
    friend R operator*(const R& a, long b) {
        R r;
        fmpz_poly_q_scalar_mul_si(r.v, a.v, b);
        return r;
    }
    friend R operator/(const R& a, const R& b) {
        if (!b) throw std::logic_error("Zero divisor in a relative reduction.");
        R r;
        fmpz_poly_q_div(r.v, a.v, b.v);
        return r;
    }
    size_t size() const { return v->num->length + v->den->length; }
    std::vector<Q> jet(int bound) const {
        std::vector<Q> result;
        if (!*this || bound <= 0) return result;
        if (bound > 2048) throw Declined{};
        if (v->den->length == 1) bound = std::min<int>(bound, v->num->length);
        const Z d = coeff(v->den, 0);
        if (!d) throw std::logic_error("A Taylor coefficient has a pole.");
        for (int i = 0; i < bound; ++i) {
            Q c = coeff(v->num, i);
            for (int j = 1; j <= i && j < v->den->length; ++j)
                c -= coeff(v->den, j) * result[i - j];
            result.push_back(c / d);
        }
        return result;
    }
    R remainder(int q) const {
        if (!q || !*this) return {};
        if (v->den->length == 1) {
            if (v->num->length <= q) return *this;
            R low = *this;
            fmpz_poly_truncate(low.v->num, q);
            fmpz_poly_q_canonicalise(low.v);
            return low;
        }
        R r;
        int i = 0;
        for (const auto& a : jet(q)) {
            if (a) r += R(a, i);
            ++i;
        }
        return r;
    }
};

using Key = std::vector<int>;
using Poly = std::map<Key, R>;
using Vec = std::map<int, R>;
template <class T> void add(std::map<T, R>& p, const T& k, R c) {
    if (!c) return;
    if (c.size() > 512) throw Declined{};
    for (auto p : {c.v->num, c.v->den}) {
        auto bits = fmpz_poly_max_bits(p);
        if (bits > 32000 || bits < -32000) throw Declined{};
    }
    auto [it, fresh] = p.try_emplace(k, std::move(c));
    if (!fresh) {
        it->second += c;
        if (!it->second) p.erase(it);
    }
}
template <class T> void scale(std::map<T, R>& p, const R& c) {
    for (auto& [k, r] : p)
        r = r * c;
}
void combine(Vec& v, const Vec& w, const R& c, int offset = 0) {
    if (c)
        for (const auto& [i, r] : w)
            add(v, i + offset, r * c);
}
Key sum(Key a, const Key& b) {
    for (size_t j = 0; j < a.size(); ++j)
        a[j] += b[j];
    return a;
}
Key difference(Key a, const Key& b) {
    for (size_t j = 0; j < a.size(); ++j)
        a[j] -= b[j];
    return a;
}
bool divides(const Key& a, const Key& b) {
    for (size_t j = 0; j < a.size(); ++j)
        if (a[j] > b[j]) return false;
    return true;
}
void multiple(Poly& p, const Poly& r, const R& c, const Key& shift, Budget& cost, int cap = 0) {
    cost.spend(r.size());
    for (const auto& [k, v] : r) {
        if (cap && k[0] + shift[0] > cap) break;
        add(p, sum(k, shift), v * c);
    }
}

struct Relation {
    Poly g;
    std::vector<Poly> h;
    int cap;
    Relation(size_t n, int limit) : h(n), cap(limit) {}
    const Key& head() const { return cap ? g.begin()->first : g.rbegin()->first; }
    const R& leading() const { return cap ? g.begin()->second : g.rbegin()->second; }
    void include(const Relation& row, const Key& shift, const R& c, Budget& cost) {
        multiple(g, row.g, c, shift, cost, cap);
        for (size_t i = 0; i < h.size(); ++i)
            multiple(h[i], row.h[i], c, shift, cost, cap);
    }
};

struct Slice {
    Budget& cost;
    Key weights;
    size_t n;
    Poly f, df;
    std::vector<Relation> rows;
    std::map<Key, int> basis;
    std::vector<Key> monomials;
    int mu = 0, cutoff = 0, loss = 0;
    Slice(Budget& budget, Key w, const Terms& input, size_t axis)
        : cost(budget), weights(std::move(w)), n(weights.size() - 1) {
        for (const auto& [m, c] : input) {
            Key k(n + 1);
            size_t i = 1;
            for (size_t j = 0; j < m.size(); ++j)
                if (j != axis) {
                    k[i] = m[j].get_si();
                    k[0] += k[i] * weights[i];
                    ++i;
                }
            add(f, k, R(c, m[axis].get_si()));
        }
        for (const auto& [k, c] : f)
            add(df, k, c.derivative());
    }
    const Relation* divisor(const Key& k) const {
        for (const auto& r : rows)
            if (divides(r.head(), k)) return &r;
        return nullptr;
    }
    Key common(Key a, const Key& b) const {
        for (size_t j = 1; j <= n; ++j)
            if (b[j] > a[j]) {
                a[0] += (b[j] - a[j]) * weights[j];
                a[j] = b[j];
            }
        return a;
    }
    // A positive cap reverses the order in transverse degree.
    // All leading coefficients must be units at the marked parameter.
    bool build(int cap = 0) {
        rows.clear();
        basis.clear();
        monomials.clear();
        mu = loss = cutoff = 0;
        const Key unit(n + 1);
        std::vector<Poly> gradient(n);
        std::set<std::tuple<Key, size_t, size_t>> pairs;
        auto insert = [&](Relation r) {
            while (!r.g.empty()) {
                auto p = divisor(r.head());
                if (!p) break;
                const R c = -r.leading();
                r.include(*p, difference(r.head(), p->head()), c, cost);
            }
            if (r.g.empty()) return;
            const auto& lc = r.leading();
            if (lc.order()) throw Declined{};
            R inverse = R(1) / lc;
            scale(r.g, inverse);
            for (auto& h : r.h)
                scale(h, inverse);
            if (rows.size() >= 64) throw Declined{};
            for (size_t j = 0; j < rows.size(); ++j) {
                auto l = common(r.head(), rows[j].head());
                if ((!cap || l[0] <= cap) && l[0] < r.head()[0] + rows[j].head()[0])
                    pairs.emplace(std::move(l), j, rows.size());
            }
            rows.push_back(std::move(r));
        };
        for (size_t i = 1; i <= n; ++i) {
            Relation r(n, cap);
            for (const auto& [e, c] : f)
                if (e[i]) {
                    Key k = e;
                    k[0] -= weights[i];
                    --k[i];
                    gradient[i - 1].emplace(std::move(k), c * e[i]);
                }
            if (gradient[i - 1].empty()) throw Declined{};
            multiple(r.g, gradient[i - 1], 1, unit, cost, cap);
            r.h[i - 1].emplace(unit, 1);
            insert(std::move(r));
        }
        while (!pairs.empty()) {
            auto [l, i, j] = *pairs.begin();
            pairs.erase(pairs.begin());
            if (std::any_of(rows.begin(), rows.end(), [&](const Relation& t) {
                    return divides(t.head(), l) && common(t.head(), rows[i].head()) != l &&
                           common(t.head(), rows[j].head()) != l;
                }))
                continue;
            Relation r(n, cap);
            r.include(rows[i], difference(l, rows[i].head()), 1, cost);
            r.include(rows[j], difference(l, rows[j].head()), -1, cost);
            insert(std::move(r));
        }
        std::set<Key> todo{unit};
        while (!todo.empty()) {
            Key k = *todo.begin();
            todo.erase(todo.begin());
            if (divisor(k)) continue;
            if (cap && k[0] >= cap) return false;
            if (mu >= (cap ? max_local_mu : max_mu)) throw Declined{};
            basis.emplace(k, mu++);
            monomials.push_back(k);
            for (size_t j = 1; j <= n; ++j) {
                k[0] += weights[j];
                ++k[j];
                todo.insert(k);
                k[0] -= weights[j];
                --k[j];
            }
        }
        if (!mu) throw Declined{};
        if (!cap) return true;
        cutoff = monomials.back()[0] + 1;
        // The staircase determines the local algebra. Restore the
        // exact tails of all relations from the original gradients
        // before any division involving powers of u.
        for (auto& row : rows) {
            const auto leading = row.head();
            row.g.clear();
            for (size_t i = 0; i < n; ++i) {
                const auto& h = row.h[i];
                if (h.empty()) continue;
                loss = std::max(loss, leading[0] + weights[i + 1] - h.begin()->first[0]);
                for (const auto& [k, c] : h)
                    multiple(row.g, gradient[i], c, k, cost);
            }
            if (row.g.empty() || row.head() != leading || !fmpz_poly_q_is_one(row.leading().v))
                throw std::logic_error("Invalid lift of a relative gradient relation.");
        }
        if (*std::max_element(weights.begin(), weights.end()) == 1) loss = std::min(loss, cutoff + 1);
        return true;
    }
};

// Columnwise division by the relative gradient ideal, retaining
// the divergence corrections in the higher powers of u.
struct Connection {
    Slice& y;
    int mu;
    std::map<std::pair<Key, int>, Vec> table;
    std::vector<std::vector<Vec>> actions[2];
    Vec zero;

    explicit Connection(Slice& slice) : y(slice), mu(y.mu) {}
    const Vec& coefficient(const Key& k, int p, int depth = 0) {
        if (y.cutoff && k[0] >= y.cutoff + p * y.loss) return zero;
        y.cost.spend();
        if (depth > 800 || k[0] > 640 || table.size() > 250000) throw Declined{};
        auto [it, fresh] = table.try_emplace({k, p});
        Vec& v = it->second;
        if (!fresh) return v;
        auto b = y.basis.find(k);
        if (b != y.basis.end()) {
            if (!p) v.emplace(b->second, 1);
            return v;
        }
        const auto* row = y.divisor(k);
        if (!row) throw std::logic_error("Missing relative gradient divisor.");
        auto shift = difference(k, row->head());
        auto use = [&](const Key& m, int j, const R& c) {
            const auto& w = coefficient(m, j, depth + 1);
            y.cost.spend(w.size());
            combine(v, w, c);
        };
        for (const auto& [m, c] : row->g)
            if (m != row->head()) use(sum(m, shift), p, -c);
        if (p > 0)
            for (size_t i = 1; i <= y.n; ++i)
                for (const auto& [e, c] : row->h[i - 1])
                    if (e[i] + shift[i]) {
                        Key m = sum(e, shift);
                        int power = m[i];
                        --m[i];
                        m[0] -= y.weights[i];
                        use(m, p - 1, c * power);
                    }
        return v;
    }
    const Vec& column(bool param, int i, int p) {
        if (p > max_layers + 1) throw Declined{};
        auto& cols = actions[param];
        if (cols.empty()) cols.resize(mu);
        while (static_cast<int>(cols[i].size()) <= p) {
            Vec a;
            for (const auto& [k, c] : param ? y.df : y.f) {
                const auto& v = coefficient(sum(k, y.monomials[i]), cols[i].size());
                y.cost.spend(v.size());
                combine(a, v, -c);
            }
            cols[i].push_back(std::move(a));
        }
        return cols[i][p];
    }
    // A component j in layer -d has index j-d*mu. Return only
    // the constant and negative terms of the action.
    Vec apply(const Vec& v, bool param) {
        Vec out;
        for (const auto& [a, c] : v) {
            int d = (mu - 1 - a) / mu;
            int j = a + d * mu;
            add(out, a, param ? c.derivative() : c * d);
            for (int r = 0; r <= d + 1; ++r) {
                const auto& z = column(param, j, r);
                y.cost.spend(z.size());
                combine(out, z, c, (r - d - 1) * mu);
            }
        }
        return out;
    }
};

// For the quotient at the origin keep the forced image of each
// generator in the delta module, with parameter s still free.
using Label = std::map<std::pair<int, int>, Q>;
void term(Label& p, int d, int j, const Q& c) {
    if (!c) return;
    auto& a = p[{d, j}];
    a += c;
    if (!a) p.erase({d, j});
}
Label action(const Label& p, bool param) {
    Label out;
    for (const auto& [key, c] : p)
        term(out, key.first + int(param), key.second + int(!param), c);
    return out;
}
void times(Label& p, const Label& r, const R& c) {
    if (!c || r.empty()) return;
    // t acts by minus differentiation in the derivative variable.
    auto a = c.jet(r.rbegin()->first.first + 1);
    for (const auto& [key, q] : r) {
        Q b = q;
        for (int i = 0; i < static_cast<int>(a.size()) && i <= key.first; ++i) {
            term(p, key.first - i, key.second, b * a[i]);
            b *= i - key.first;
        }
    }
}

struct RowData {
    Vec v;
    Label image;
    void include(const RowData& r, const R& c) {
        combine(v, r.v, c);
        times(image, r.image, c);
    }
    void normalize(int order) {
        R c = R(Q(1), order) / v.begin()->second;
        if (!fmpz_poly_q_is_one(c.v)) {
            scale(v, c);
            Label old;
            old.swap(image);
            times(image, old, c);
        }
    }
    void negative(bool point) {
        if (point && v.count(0)) term(image, 0, 0, -v.at(0).at_zero());
        v.erase(v.lower_bound(0), v.end());
    }
};

// Triangular generators for a submodule of a free Q[t]_(t) module.
// Pivots are pure powers of t. Earlier columns correspond to deeper
// negative powers of u, so a depth truncation just discards rows.
struct Frame {
    std::map<int, RowData> rows;
    Budget* cost;
    explicit Frame(Budget& budget) : cost(&budget) {}
    // Whenever a new pivot is found, make all entries above it
    // canonical before considering another input. This avoids
    // large rational functions in the subsequent reductions.
    void insert(RowData r) {
        while (!r.v.empty()) {
            r = reduce(std::move(r));
            if (r.v.empty()) return;
            int k = r.v.begin()->first;
            r.normalize(r.v.begin()->second.order());
            auto current = rows.try_emplace(k).first;
            std::swap(r, current->second);
            auto it = std::next(current);
            while (it != rows.begin()) {
                --it;
                auto& row = it->second;
                if (it != current && !row.v.count(k)) continue;
                auto head = row.v.extract(row.v.begin());
                row = reduce(std::move(row), false, k);
                row.v.insert(std::move(head));
            }
        }
    }
    // Return the coefficientwise Q-linear normal form. In exact
    // mode a remainder would contradict the preceding membership test.
    RowData reduce(RowData r, bool exact = false, int start = std::numeric_limits<int>::min()) const {
        for (auto it = r.v.lower_bound(start); it != r.v.end();) {
            int k = it->first;
            auto p = rows.find(k);
            if (p != rows.end()) {
                const auto& g = p->second;
                const auto& lc = g.v.begin()->second;
                R tail = it->second.remainder(lc.order());
                tail -= it->second;
                if (tail) {
                    cost->spend(g.v.size());
                    r.include(g, tail / lc);
                }
            }
            it = r.v.upper_bound(k);
        }
        if (exact && !r.v.empty()) throw std::logic_error("Uncertified relative relation.");
        return r;
    }
    Frame cut(int bound) const {
        Frame r(*cost);
        r.rows.insert(rows.lower_bound(bound), rows.end());
        return r;
    }
    bool same_pivots(const Frame& other) const {
        if (rows.size() != other.rows.size()) return false;
        auto it = other.rows.begin();
        for (const auto& [i, r] : rows) {
            if (i != it->first || r.v.begin()->second.order() != it->second.v.begin()->second.order())
                return false;
            ++it;
        }
        return true;
    }
};

struct Matrix {
    fmpz_mat_t data;
    Matrix(int m, int n) { fmpz_mat_init(data, m, n); }
    ~Matrix() { fmpz_mat_clear(data); }
    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;
    void put(int i, int j, const Z& z) { fmpz_set_mpz(fmpz_mat_entry(data, i, j), z.get_mpz_t()); }
    void row(int i, const Row& entries) {
        Z d = 1;
        for (const auto& q : entries)
            d = lcm(d, q.get_den());
        for (size_t j = 0; j < entries.size(); ++j)
            put(i, j, entries[j].get_num() * (d / entries[j].get_den()));
    }
};

struct Lattice {
    Connection& conn;
    Budget& cost;
    int mu, depth = 0;
    bool point;
    Frame here, next;
    int lambda = 0;
    Lattice(Connection& c, bool q) : conn(c), cost(c.y.cost), mu(c.mu), point(q), here(cost), next(cost) {}
    RowData constant(int i) const {
        RowData r;
        r.v.emplace(i, 1);
        if (point && !i) term(r.image, 0, 0, 1);
        return r;
    }
    RowData operate(const RowData& r, bool param) { return {conn.apply(r.v, param), action(r.image, param)}; }
    template <class F> void basis(F operation) const {
        for (int j = 0; j < mu; ++j)
            operation(constant(j));
        for (const auto& [i, r] : here.rows)
            operation(r);
    }
    RowData raise(const RowData& r) {
        auto z = operate(r, true);
        if (lambda) z.include(operate(r, false), lambda);
        return z;
    }
    // With H = nabla_t + lambda*T, the next leading rows must
    // be exactly H applied to the present leading rows, without
    // any rank loss. Multiplication by u gives the reverse inclusion
    // of leading lattices in the same ambient free module.
    bool regular(int bound) {
        const int n = std::distance(next.rows.begin(), next.rows.lower_bound(bound));
        if (n != std::distance(here.rows.begin(), here.rows.lower_bound(bound + mu))) return false;
        if (!n) return true;
        // The trial rows already belong to the next module. Test
        // generation modulo t in that free module, by Nakayama.
        Matrix matrix(n, n);
        for (int c : {0, 1, -1}) {
            lambda = c;
            int j = 0;
            for (const auto& [i, r] : here.rows) {
                if (i >= bound + mu) break;
                auto v = raise(r).v;
                v.erase(v.lower_bound(bound), v.end());
                Row values;
                for (const auto& [k, w] : next.rows) {
                    if (k >= bound) break;
                    R a;
                    auto it = v.find(k);
                    if (it != v.end()) {
                        a = it->second / w.v.begin()->second;
                        for (const auto& [l, b] : w.v) {
                            if (l >= bound) break;
                            add(v, l, -a * b);
                        }
                    }
                    values.push_back(a.at_zero());
                }
                if (!v.empty()) throw std::logic_error("The leading action did not reduce.");
                matrix.row(j++, values);
            }
            if (rational::rank(matrix.data) == n) return true;
        }
        return false;
    }
    void close() {
        for (int round = 0; round < 32 && depth < max_layers; ++round) {
            basis([&](const RowData& r) {
                for (bool param : {false, true}) {
                    auto g = operate(r, param);
                    g.negative(point);
                    next.insert(std::move(g));
                }
            });
            const int bound = -depth * mu;
            auto lower = next.cut(bound);
            if (!here.same_pivots(lower)) {
                here = std::move(lower);
            } else if (depth && regular(bound)) {
                return;
            } else {
                here = next;
                ++depth;
            }
        }
        throw Declined{};
    }
    // The maps G -> G' and the actions P,T must respect the labels.
    // The whole image of u G' must map to zero. These conditions
    // extend up the free H tail and suffice in every depth.
    Terms point_polynomial() {
        local::Basis constraints;
        auto impose = [&](RowData r) {
            r.negative(true);
            auto checked = next.reduce(std::move(r), true);
            std::map<int, Terms> by_derivative;
            for (const auto& [key, c] : checked.image)
                by_derivative[key.first].emplace(Powers{key.second}, c);
            for (auto& [d, p] : by_derivative)
                constraints.push_back(std::move(p));
        };
        basis([&](const RowData& r) {
            impose(r);
            for (bool param : {false, true})
                impose(operate(r, param));
        });
        for (const auto& [i, r] : next.rows) {
            RowData shifted;
            combine(shifted.v, r.v, 1, mu);
            impose(std::move(shifted));
        }
        if (constraints.empty()) throw Declined{};
        auto p = local::polynomial_gcd(constraints, 1, true);
        if (!p) throw Declined{};
        return *p;
    }
};

// Scalar relations among elements with rational function coefficients.
// Clear a common polynomial denominator at each coordinate, then
// equate coefficients over Q using the shared echelon backend.
Terms dependence(const std::vector<Vec>& vectors) {
    std::map<int, std::map<int, const R*>> rows;
    const int count = vectors.size();
    for (int j = 0; j < count; ++j)
        for (const auto& [i, c] : vectors[j])
            rows[i][j] = &c;
    int length = 0;
    std::vector<R> denominators;
    for (const auto& [i, entries] : rows) {
        R lcm(1);
        for (const auto& [j, c] : entries) {
            fmpz_poly_lcm(lcm.v->num, lcm.v->num, c->v->den);
            if (lcm.size() > 4096) throw Declined{};
        }
        int n = 0;
        for (const auto& [j, c] : entries)
            n = std::max<int>(n, lcm.v->num->length + c->v->num->length - c->v->den->length);
        if (n > 100000 - length) throw Declined{};
        length += n;
        denominators.push_back(std::move(lcm));
    }
    if (!length) return {{Powers{0}, 1}};
    if (length * count > 2400000) throw Declined{};
    Matrix m(length, count);
    int offset = 0, i = 0;
    for (const auto& [k, entries] : rows) {
        const auto& d = denominators[i++];
        int n = 0;
        for (const auto& [j, c] : entries) {
            R a;
            fmpz_poly_divexact(a.v->num, d.v->num, c->v->den);
            fmpz_poly_mul(a.v->num, a.v->num, c->v->num);
            n = std::max<int>(n, a.v->num->length);
            for (int r = 0; r < a.v->num->length; ++r)
                fmpz_set(fmpz_mat_entry(m.data, r + offset, j), a.v->num->coeffs + r);
        }
        offset += n;
    }
    if (offset != length) throw std::logic_error("Relative coefficient length mismatch.");
    rational::Echelon reduced(length, count);
    int rank = rational::rref(reduced.numerators, reduced.den, m.data);
    if (rank == count) return {};
    Terms p{{Powers{rank}, 1}};
    Z d;
    fmpz_get_mpz(d.get_mpz_t(), reduced.den);
    for (int j = 0; j < rank; ++j) {
        Z a;
        fmpz_get_mpz(a.get_mpz_t(), fmpz_mat_entry(reduced.numerators, j, rank));
        if (a) p.emplace(Powers{j}, -Q(a) / d);
    }
    return p;
}

// Generic fibre of the line module over Q(t). Leading columns
// are eliminated in reverse order, even when their pivots are not
// units in the local ring.
using Generic = std::map<int, Vec>;
Generic fibre(const Frame& relations, const std::vector<int>& ids) {
    Generic g;
    for (auto i = ids.rbegin(); i != ids.rend(); ++i) {
        auto it = relations.rows.find(*i);
        if (it == relations.rows.end()) {
            g[*i][*i] = 1;
            continue;
        }
        const auto& row = it->second.v;
        Vec v;
        for (auto j = std::next(row.begin()); j != row.end(); ++j)
            combine(v, g.at(j->first), j->second);
        scale(v, R(-1) / row.begin()->second);
        g.emplace(*i, std::move(v));
    }
    return g;
}

using RatVec = std::map<int, Q>;
using RatSpace = std::vector<RatVec>;
void enter(RatVec& v, int i, const Q& c) {
    if (!c) return;
    auto& a = v[i];
    a += c;
    if (!a) v.erase(i);
}
void append(RatVec& v, const RatVec& b, const Q& s) {
    if (s)
        for (const auto& [i, c] : b)
            enter(v, i, c * s);
}

// Split off a lattice in the generic fibre by choosing generators
// with smallest valuations in successive projections. Quotienting
// by these lifts leaves the torsion in triangular coordinates.
struct Piece {
    struct Pivot {
        int i;
        Vec image, lift;
    };
    struct Axis {
        int width, offset;
    };
    Frame torsion;
    int first, dimension = 0, limit = 0;
    std::map<int, Axis> axes;
    std::vector<Pivot> pivots;
    std::map<int, RatVec> wrap;
    const Generic& generic;

    Piece(const Frame& rel, const Generic& g, int bound) : torsion(rel.cut(bound)), first(bound), generic(g) {
        std::map<int, Vec> columns;
        for (const auto& [i, r] : g)
            if (i >= first && !r.empty()) columns.emplace(i, r);
        while (!columns.empty()) {
            int k = columns.begin()->second.begin()->first;
            for (const auto& item : columns)
                k = std::min(k, item.second.begin()->first);
            int id = 0, best = std::numeric_limits<int>::max();
            for (auto& [j, r] : columns) {
                auto p = r.find(k);
                if (p == r.end()) continue;
                int a = p->second.valuation();
                if (a < best || (a == best && j > id)) {
                    best = a;
                    id = j;
                }
            }
            auto v = columns.extract(id);
            Vec w = {{id, 1}};
            combine(w, project(g.at(id), true), -1);
            pivots.push_back({id, std::move(v.mapped()), std::move(w)});
            const auto& b = pivots.back().image;
            for (auto it = columns.begin(); it != columns.end();) {
                auto& r = it->second;
                if (auto p = r.find(k); p != r.end()) {
                    R a = -p->second / b.at(k);
                    a.order();
                    combine(r, b, a);
                }
                if (r.empty())
                    it = columns.erase(it);
                else
                    ++it;
            }
            torsion.insert({{{id, 1}}, {}});
        }
        // Clear all tails, including those which preceded the new
        // relations killing the chosen generic basis.
        int last = 0;
        for (auto it = torsion.rows.rbegin(); it != torsion.rows.rend(); ++it) {
            auto& v = it->second;
            auto head = v.v.extract(it->first);
            v = torsion.reduce(std::move(v));
            v.v.insert(std::move(head));
            const int d = v.v.begin()->second.order();
            if (d) {
                axes[it->first] = {d, last};
                last += d;
            }
        }
        dimension = last;
        if (torsion.rows.size() != static_cast<size_t>(std::distance(g.lower_bound(first), g.end())))
            throw std::logic_error("The generic lattice does not span.");
        if (dimension > 2000 || pivots.size() > 64) throw Declined{};
        std::map<int, int> index;
        for (auto it = axes.rbegin(); it != axes.rend(); ++it) {
            const auto& [i, a] = *it;
            const auto& v = torsion.rows.at(i).v;
            int length = a.width;
            for (auto k = std::next(v.begin()); k != v.end(); ++k) {
                length = std::max(length, a.width + index.at(k->first) - k->second.order());
                int j = 0;
                for (const auto& c : k->second.jet(axes.at(k->first).width)) {
                    enter(wrap[a.offset + a.width - 1], axes.at(k->first).offset + j, -c);
                    ++j;
                }
            }
            index[i] = length;
            limit = std::max(limit, length);
            wrap.try_emplace(a.offset + a.width - 1);
        }
    }
    Vec project(Vec image, bool partial = false) const {
        Vec v;
        for (const auto& p : pivots) {
            int k = p.image.begin()->first;
            auto found = image.find(k);
            if (found == image.end()) continue;
            R a = found->second / p.image.at(k);
            if (a.valuation() < 0) throw Declined{};
            combine(v, p.lift, a);
            combine(image, p.image, -a);
        }
        if (!partial && !image.empty()) throw Declined{};
        return v;
    }
    Vec section(const Vec& v) const {
        Vec h;
        for (const auto& [i, c] : v)
            combine(h, generic.at(i), c);
        return project(std::move(h));
    }
    Vec lift(int i) const {
        auto v = project(generic.at(i));
        scale(v, -1);
        add(v, i, 1);
        return v;
    }
    RatVec encode(Vec v) const {
        auto g = torsion.reduce({std::move(v), {}});
        RatVec out;
        for (const auto& [i, c] : g.v) {
            const auto& a = axes.at(i);
            int k = 0;
            for (const auto& z : c.jet(a.width)) {
                enter(out, a.offset + k, z);
                ++k;
            }
        }
        return out;
    }
    RatVec shift(const RatVec& v) const {
        RatVec out;
        for (const auto& [i, c] : v) {
            auto it = wrap.find(i);
            if (it == wrap.end())
                enter(out, i + 1, c);
            else
                append(out, it->second, c);
        }
        return out;
    }
};
// Image of H on the torsion of the lower part has independent
// columns since [H,t]=1 and H is injective on point modules.
struct Eliminate {
    std::map<int, RatVec> rules;
    std::map<int, int> basis;
    Eliminate(RatSpace& rows, int n) {
        if (static_cast<int>(rows.size()) > n) throw std::logic_error("Relative torsion dimension mismatch.");
        // Quotient by short batches, selecting infrequent columns
        // first so that the next batch keeps small support.
        std::vector<int> order;
        while (!rows.empty()) {
            int count = std::min<int>(32, rows.size());
            std::vector<int> frequency(n);
            for (const auto& v : rows)
                for (const auto& [j, c] : v)
                    ++frequency[j];
            std::stable_sort(rows.begin(), rows.end(),
                             [](const auto& a, const auto& b) { return a.size() > b.size(); });
            std::set<std::pair<int, int>> keys;
            for (int i = 0; i < count; ++i)
                for (const auto& [j, c] : rows[rows.size() - 1 - i])
                    keys.emplace(frequency[j], j);
            std::vector<int> columns, position(n);
            for (const auto& pair : keys) {
                position[pair.second] = columns.size();
                columns.push_back(pair.second);
            }
            const int width = columns.size();
            Matrix m(count, width);
            for (int i = 0; i < count; ++i) {
                auto& v = rows.back();
                Z d = 1;
                for (const auto& [j, c] : v)
                    d = lcm(d, c.get_den());
                for (const auto& [j, c] : v)
                    m.put(i, position[j], c.get_num() * (d / c.get_den()));
                rows.pop_back();
            }
            rational::Echelon reduced(count, width);
            if (rational::rref(reduced.numerators, reduced.den, m.data) != count)
                throw std::logic_error("Noninjective action on relative torsion.");
            Z d;
            fmpz_get_mpz(d.get_mpz_t(), reduced.den);
            for (int i = 0; i < count; ++i) {
                int k = 0;
                while (k < width && fmpz_is_zero(fmpz_mat_entry(reduced.numerators, i, k)))
                    ++k;
                const int pivot = columns.at(k);
                order.push_back(pivot);
                auto& v = rules[pivot];
                for (int j = k + 1; j < width; ++j) {
                    auto a = fmpz_mat_entry(reduced.numerators, i, j);
                    if (fmpz_is_zero(a)) continue;
                    Z b;
                    fmpz_get_mpz(b.get_mpz_t(), a);
                    v.emplace(columns[j], -Q(b) / d);
                }
                for (auto& u : rows) {
                    auto hit = u.extract(pivot);
                    if (hit) append(u, v, hit.mapped());
                }
            }
        }
        // Each quotient relation only uses surviving coordinates.
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            RatVec z;
            auto& v = rules.at(*it);
            for (const auto& [j, c] : v) {
                auto hit = rules.find(j);
                if (hit != rules.end())
                    append(z, hit->second, c);
                else
                    enter(z, j, c);
            }
            v.swap(z);
        }
        int index = 0;
        for (int i = 0; i < n; ++i)
            if (!rules.count(i)) basis.emplace(i, index++);
    }
    void reduce(RatVec& dest, const RatVec& v) const {
        for (const auto& [i, c] : v) {
            auto p = rules.find(i);
            if (p == rules.end())
                enter(dest, basis.at(i), c);
            else
                for (const auto& [j, d] : p->second)
                    enter(dest, basis.at(j), c * d);
        }
    }
};

// The depth filtration of N/uN starts with G/uG'. In higher
// filtration degrees H identifies successive graded pieces. A word
// with coefficient at index j + i*stride denotes H^i times the
// coefficient times generator j, with coefficients on the right of H.
struct Orbit {
    Lattice& lat;
    Frame top, relations;
    int mu, cut, stride;
    struct Step {
        Vec here, higher;
    };
    std::map<int, Step> table;
    std::map<int, Vec> lower;

    explicit Orbit(Lattice& l)
        : lat(l), top(l.cost), relations(l.cost), mu(l.mu), cut(-l.depth * l.mu),
          stride((l.depth + 1) * l.mu) {
        for (const auto& [i, r] : lat.here.rows) {
            if (i >= cut + mu) break;
            Vec v = lat.raise(r).v;
            v.erase(v.lower_bound(cut), v.end());
            add(v, i + stride, -1);
            top.insert({std::move(v), {}});
        }
        for (const auto& [i, r] : lat.next.rows) {
            Vec v;
            combine(v, r.v, 1, mu);
            auto z = coordinates(std::move(v));
            if (z.empty()) throw std::logic_error("Missing relative relation.");
            const int pivot = z.begin()->first;
            relations.rows.emplace(pivot, RowData{std::move(z), {}});
        }
    }
    Vec coordinates(Vec v) {
        Vec out;
        while (!v.empty() && v.begin()->first < 0) {
            int i = v.begin()->first;
            auto p = lat.here.rows.find(i);
            if (p == lat.here.rows.end()) throw std::logic_error("Invalid relative coordinates.");
            const Vec& g = p->second.v;
            R a = v.begin()->second / g.begin()->second;
            a.order();
            combine(v, g, -a);
            out.emplace(i, std::move(a));
        }
        out.merge(v);
        return out;
    }
    Vec norm(Vec v) const { return relations.reduce({std::move(v), {}}).v; }
    Vec generator(int j) const {
        if (j >= 0) return {{j, 1}};
        return lat.here.rows.at(j).v;
    }
    const Step& transform(int j) {
        auto [p, fresh] = table.try_emplace(j);
        auto& step = p->second;
        if (!fresh) return step;
        auto z = lat.conn.apply(generator(j), false);
        if (!z.empty() && z.begin()->first < cut) {
            RowData deep;
            deep.v.insert(z.begin(), z.lower_bound(cut));
            auto lift = top.reduce(std::move(deep));
            if (!lift.v.empty() && lift.v.begin()->first < mu)
                throw std::logic_error("The top relative relation did not reduce.");
            Vec b, v;
            combine(b, lift.v, 1, -stride);
            for (const auto& [k, c] : b)
                combine(v, generator(k), c);
            combine(z, lat.raise({v, {}}).v, -1);
            step.higher = norm(std::move(b));
        }
        step.here = norm(coordinates(std::move(z)));
        return step;
    }
    const Vec& shifted(int j) {
        auto [p, fresh] = lower.try_emplace(j);
        if (fresh) p->second = norm(coordinates(lat.raise({generator(j), {}}).v));
        return p->second;
    }
    Vec reduce(Vec v) {
        if (v.empty()) return {};
        const int levels = (v.rbegin()->first - cut) / stride;
        if (levels > 256) throw Declined{};
        Vec result;
        for (int p = levels; p >= 0; --p) {
            Vec a;
            for (auto it = v.lower_bound(cut + p * stride); it != v.end(); ++it)
                a.emplace(it->first - p * stride, it->second);
            v.erase(v.lower_bound(cut + p * stride), v.end());
            a = norm(std::move(a));
            for (auto& [j, c] : a) {
                if (!p || j < cut + mu) {
                    result.emplace(j + p * stride, std::move(c));
                } else {
                    combine(v, shifted(j), c, (p - 1) * stride);
                    add(v, j + (p - 1) * stride, c.derivative());
                }
            }
        }
        return result;
    }
    Vec advance(const Vec& v) {
        Vec word;
        for (const auto& [i, c] : v) {
            int offset = ((i - cut) / stride) * stride;
            int k = i - offset;
            const auto& step = transform(k);
            combine(word, step.here, c, offset);
            if (!step.higher.empty()) {
                combine(word, step.higher, c, offset + stride);
                combine(word, step.higher, -c.derivative(), offset);
            }
        }
        return reduce(std::move(word));
    }

    std::vector<int> ids() const {
        std::vector<int> g;
        for (const auto& [i, r] : lat.here.rows)
            g.push_back(i);
        for (int i = 0; i < mu; ++i)
            g.push_back(i);
        return g;
    }
    Vec horizontal(const Vec& v) {
        Vec out;
        for (const auto& [i, c] : v) {
            combine(out, shifted(i), c);
            add(out, i, c.derivative());
        }
        return out;
    }
    // T v = a + H b with b torsion. This is possible when the
    // generic projection of b lifts to the part of depth < k.
    Step split(const Vec& v, const Piece& lo) {
        Step s;
        for (const auto& [i, c] : v) {
            const auto& b = transform(i);
            combine(s.here, b.here, c);
            if (!b.higher.empty()) {
                combine(s.higher, b.higher, c);
                combine(s.here, b.higher, -c.derivative());
            }
        }
        if (!s.higher.empty()) {
            auto low = lo.section(s.higher);
            combine(s.here, horizontal(low), 1);
            combine(s.higher, low, -1);
        }
        return s;
    }

    // Append a companion matrix for the action on the generic
    // fibre. Detect the first dependence of I,T,... over Q, using
    // all entries in Q(t). No choice of a specialization is needed.
    void generic_block(RatSpace& columns, const std::vector<int>& free, const Generic& action) {
        if (free.empty()) return;
        const int n = free.size();
        std::vector<Vec> vectors;
        Vec v;
        for (int i = 0; i < n; ++i)
            v[i * n + i] = 1;
        for (int step = 0; step <= n; ++step) {
            vectors.push_back(std::move(v));
            if (step) {
                auto p = dependence(vectors);
                if (!p.empty()) {
                    const int start = columns.size();
                    columns.resize(start + step);
                    for (int i = 0; i < step - 1; ++i)
                        columns[start + i][start + i + 1] = 1;
                    for (const auto& [e, c] : p)
                        if (e[0] < step) columns.back()[start + e[0].get_si()] = -c;
                    return;
                }
            }
            v.clear();
            for (const auto& [k, c] : vectors.back()) {
                for (const auto& [j, r] : action.at(free[k % n])) {
                    auto at = std::find(free.begin(), free.end(), j);
                    if (at == free.end()) throw std::logic_error("Unexpected generic column.");
                    add(v, (k / n) * n + int(at - free.begin()), r * c);
                }
            }
        }
        throw std::logic_error("No scalar polynomial on the generic fibre.");
    }

    // A bounded lattice gives a finite R-module carrying a connection
    // in the parameter. Its torsion must vanish. T is horizontal, so
    // the matrix on a single fibre has the full minimal polynomial.
    RootOrders bounded() {
        const auto g = ids();
        std::map<int, int> index;
        for (int i = 0; i < static_cast<int>(g.size()); ++i)
            index[g[i]] = i;
        auto at_zero = [&](const Vec& v) {
            RatVec z;
            for (const auto& [j, c] : v)
                enter(z, index.at(j), c.at_zero());
            return z;
        };
        RatSpace rows;
        for (const auto& [i, r] : relations.rows)
            rows.push_back(at_zero(r.v));
        Eliminate quotient(rows, g.size());
        const int n = quotient.basis.size();
        if (n != mu) throw std::logic_error("Relative residue rank mismatch.");
        RatSpace columns(n);
        for (const auto& [j, k] : quotient.basis) {
            const auto& s = transform(g[j]);
            if (!s.higher.empty()) throw std::logic_error("Unbounded image of a finite relative basis.");
            quotient.reduce(columns[k], at_zero(s.here));
        }
        auto orders = residue_orders(columns);
        if (!orders) throw Declined{};
        return *orders;
    }

    // Compute a faithful pair of tests on the generic fibre and
    // on a finite quotient. The latter is G modulo H(U_tor) and
    // t^width G, where U consists of elements not raised past G
    // by H. The quotient sees extensions as well as point torsion.
    RootOrders finite() {
        if (lat.here.same_pivots(lat.next)) return bounded();
        const auto g = ids();
        auto f = fibre(relations, g);
        Piece a(relations, f, cut);
        Piece lo(relations, f, cut + mu);
        if (lo.pivots.size() != a.pivots.size()) throw Declined{};
        const int width = a.limit + 1;
        std::vector<int> free;
        for (const auto& p : a.pivots)
            free.push_back(p.i);
        const int d = a.dimension - lo.dimension;
        if (d < 0 || width > 256 || d + width * free.size() > 4000) throw Declined{};
        RatSpace images;
        for (const auto& [j, axis] : lo.axes) {
            auto u = lo.lift(j);
            RatVec z = a.encode(horizontal(u));
            RatVec x = a.encode(u);
            for (int p = 0; p < axis.width; ++p) {
                images.push_back(z);
                z = a.shift(z);
                append(z, x, 1);
                x = a.shift(x);
            }
        }

        Eliminate quotient(images, a.dimension);

        RatSpace columns(d + width * free.size());
        for (const auto& [j, axis] : a.axes) {
            bool used = false;
            for (int p = 0; p < axis.width; ++p)
                if (quotient.basis.count(axis.offset + p)) used = true;
            if (!used) continue;
            auto s = split(a.lift(j), lo);
            auto z = a.encode(std::move(s.here));
            auto b = a.encode(std::move(s.higher));
            for (int p = 0; p < axis.width; ++p) {
                auto it = quotient.basis.find(axis.offset + p);
                if (it != quotient.basis.end()) quotient.reduce(columns[it->second], z);
                z = a.shift(z);
                append(z, b, -1);
                b = a.shift(b);
            }
        }

        Generic action;
        int offset = d;
        for (int j : free) {
            auto s = split({{j, 1}}, lo);
            const auto& r = action[j] = a.section(s.here);
            auto z = a.encode(std::move(s.here));
            auto b = a.encode(std::move(s.higher));
            for (int p = 0; p < width; ++p) {
                quotient.reduce(columns[offset + p], z);
                z = a.shift(z);
                append(z, b, -1);
                b = a.shift(b);
            }
            int base = d;
            for (int k : free) {
                if (auto i = r.find(k); i != r.end()) {
                    int q = 0;
                    for (const auto& c : i->second.jet(width)) {
                        if (c)
                            for (int p = 0; p + q < width; ++p)
                                columns[offset + p][base + p + q] = c;
                        ++q;
                    }
                }
                base += width;
            }
            offset += width;
        }
        generic_block(columns, free, action);

        auto orders = residue_orders(columns);
        if (!orders) throw Declined{};
        return *orders;
    }
    // Without a compatible generic splitting one can keep the H
    // words. Enlarge a scalar polynomial by the first dependence
    // on each residual generator until all are killed.
    Terms polynomial() {
        Terms result{{Powers{0}, 1}};
        for (int j = 0; j < mu; ++j) {
            Vec v;
            for (int k = result.rbegin()->first[0].get_si(); k >= 0; --k) {
                if (!v.empty()) v = advance(v);
                if (auto i = result.find(Powers{k}); i != result.end()) add(v, j, R(i->second, 0));
            }
            v = reduce(v);
            if (v.empty()) continue;
            std::vector<Vec> vectors;
            std::set<int> support;
            while (true) {
                const auto old = support.size();
                for (const auto& [i, c] : v)
                    support.insert(i);
                vectors.push_back(std::move(v));
                if (support.size() == old) {
                    auto p = dependence(vectors);
                    if (!p.empty()) {
                        result = primary::multiply(result, p);
                        break;
                    }
                }
                if (vectors.size() > 256) throw Declined{};
                v = advance(vectors.back());
            }
        }
        return result;
    }
};

// The gradient in the transverse variables already gives a finite
// projection. Require that the full critical scheme on the zero fibre
// over t=0 has no point except the marked one. In the slice algebra
// of dimension mu this is equivalent to nilpotence of each coordinate
// modulo f and f_t, with exponent at most mu.
void check_centre(Connection& c) {
    auto& y = c.y;
    const int m = c.mu;
    Matrix mat(2 * m + y.n, m);
    auto evaluate = [&](const Vec& v) {
        Row r(m);
        for (const auto& [j, a] : v)
            r[j] = a.at_zero();
        return r;
    };
    for (int j = 0; j < m; ++j)
        for (bool param : {false, true})
            mat.row(2 * j + int(param), evaluate(c.column(param, j, 0)));
    const auto rank = rational::rank(mat.data);
    for (size_t i = 1; i <= y.n; ++i) {
        Row r(m);
        r[0] = 1;
        for (int p = 0; p < m; ++p) {
            Row out(m);
            bool nonzero = false;
            for (int j = 0; j < m; ++j)
                if (r[j]) {
                    auto key = y.monomials[j];
                    ++key[i];
                    key[0] += y.weights[i];
                    for (const auto& [k, a] : c.coefficient(key, 0)) {
                        y.cost.spend();
                        out[k] += a.at_zero() * r[j];
                        nonzero = true;
                    }
                }
            r.swap(out);
            if (!nonzero) break;
        }
        mat.row(2 * m + i - 1, r);
    }
    if (rational::rank(mat.data) != rank) throw Declined{};
}

RootOrders solve(const Terms& f, size_t axis, Key weights, bool point, Budget& cost, bool formal) {
    Slice y(cost, std::move(weights), f, axis);
    if (formal) {
        int cap = 16;
        while (!y.build(cap)) {
            cap *= 2;
            if (cap > 64) throw Declined{};
        }
    } else
        y.build();
    Connection c(y);
    if (!formal) check_centre(c);
    Lattice l(c, point);
    l.close();
    if (point && l.here.same_pivots(l.next)) return {};
    Terms p;
    if (point)
        p = l.point_polynomial();
    else {
        Orbit orbit(l);
        try {
            auto orders = orbit.finite();
            ++orders[-1];
            return orders;
        } catch (const Declined&) {
            p = orbit.polynomial();
        }
    }
    if (p.empty()) throw std::logic_error("The relative scalar relation vanished.");
    RootOrders orders;
    if (p.rbegin()->first[0] > 0)
        for (const auto& [linear, e] : primary::factors(p, 1)) {
            if (linear.empty() || linear.rbegin()->first != Powers{1} || !linear.count(Powers{0}))
                throw std::logic_error("Expected rational linear factors in the relative polynomial.");
            Q root = -linear.at(Powers{0}) / linear.rbegin()->second;
            if (root >= 0 || root <= -Z(y.n + 1))
                throw std::logic_error("Relative root outside the reduced range.");
            orders[root] = e;
        }
    if (!point) ++orders[-1];
    return orders;
}

// Remove the next-to-leading coefficient in a monic variable
// if this reveals a diagonal symmetry. The substitution is a
// triangular automorphism fixing the origin, with determinant one.
Terms centre_symmetries(Terms f, size_t width, size_t axis) {
    for (size_t i = 0; i < width; ++i)
        if (i != axis) {
            std::map<Z, Terms> coefficients;
            for (const auto& [e, c] : f) {
                auto a = e;
                a[i] = 0;
                coefficients[e[i]].emplace(std::move(a), c);
            }
            const auto& [d, lead] = *coefficients.rbegin();
            if (d <= 1 || d > 16 || lead.size() != 1 || !lead.count(Powers(width))) continue;
            auto found = coefficients.find(d - 1);
            if (found == coefficients.end() || found->second.size() > 2 || found->second.count(Powers(width)))
                continue;
            primary::Basis images(width);
            for (size_t j = 0; j < width; ++j) {
                Powers e(width);
                e[j] = 1;
                images[j][e] = 1;
            }
            for (const auto& [e, c] : found->second)
                images[i][e] = -c / (d * lead.begin()->second);
            Terms g = primary::substitute_all(f, images, width);
            if (g.size() > 2 * f.size() || local::max_total_degree(g) > 64) continue;
            Z step = 0;
            for (const auto& [e, c] : g)
                step = gcd(step, e[i]);
            if (step > 1) f.swap(g);
        }
    return f;
}

// A finite map to the t-axis cannot coexist with a second
// coordinate axis contained in the critical locus.
std::optional<size_t> critical_axis(const Terms& f, size_t n) {
    std::vector<bool> axes(n, true);
    for (const auto& [e, c] : f) {
        Z d = local::total_degree(e);
        for (size_t i = 0; i < n; ++i)
            if (d - e[i] < 2) axes[i] = false;
    }
    if (std::count(axes.begin(), axes.end(), true) != 1) return {};
    return std::find(axes.begin(), axes.end(), true) - axes.begin();
}

Key balanced(const Terms& f, size_t n, size_t axis) {
    Key d(n);
    for (const auto& [e, c] : f)
        if (!e[axis]) {
            size_t k = 1;
            for (size_t j = 0; j < n; ++j)
                if (j != axis) {
                    d[k] = std::max<int>(d[k], e[j].get_si());
                    ++k;
                }
        }
    const int high = *std::max_element(d.begin(), d.end());
    for (size_t i = 1; i < n; ++i) {
        if (!d[i]) throw Declined{};
        d[i] = std::min(8, (high + d[i] - 1) / d[i]);
    }
    return d;
}
} // namespace relative
} // namespace

std::optional<RootOrders> relative_roots(const sparse_json::Terms& input, const sparse_json::Row& point,
                                         bool point_quotient) {
    using namespace relative;
    const size_t width = point.size();
    if (width < 2 || width > 8 || input.size() > 128 || local::max_total_degree(input) > 64) return {};
    Terms f = input;
    if (std::any_of(point.begin(), point.end(), [](const Q& a) { return a != 0; })) {
        // The entire translated polynomial is needed for the global
        // basis over the line. Never drop terms using a jet precision.
        size_t count = 0;
        for (const auto& [e, c] : f) {
            size_t terms = 1;
            for (size_t i = 0; i < width; ++i)
                if (point[i]) {
                    terms *= 1 + e[i].get_ui();
                    if (terms > 5000) return {};
                }
            count += terms;
            if (count > 5000) return {};
        }
        primary::Basis images(width);
        for (size_t i = 0; i < width; ++i) {
            Powers e(width);
            e[i] = 1;
            images[i][e] = 1;
            if (point[i]) images[i][Powers(width)] = point[i];
        }
        f = primary::substitute_all(f, images, width);
        if (f.size() > 128) return {};
    }
    const auto axis = critical_axis(f, width);
    if (!axis) return {};
    f = centre_symmetries(std::move(f), width, *axis);
    try {
        Key one(width, 1);
        one[0] = 0;
        auto w = balanced(f, width, *axis);
        // Prefer inverse side lengths for a large disparity. For
        // comparable lengths try the ordinary graded order first.
        if (*std::max_element(w.begin(), w.end()) <= 2) std::swap(one, w);
        Budget cost{10000000};
        for (bool formal : {true, false}) {
            try {
                return solve(f, *axis, w, point_quotient, cost, formal);
            } catch (const Declined&) {
                if (!cost.left) return {};
                if (w == one) continue;
            }
            try {
                return solve(f, *axis, one, point_quotient, cost, formal);
            } catch (const Declined&) {
                if (!cost.left) return {};
            }
        }
        return {};
    } catch (const Declined&) {
        return {};
    }
}
} // namespace atlas::bernstein
