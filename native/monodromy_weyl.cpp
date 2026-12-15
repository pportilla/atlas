// Exact left Gröbner bases for Bernstein–Sato polynomials and local root tests.
#include "monodromy_weyl.hpp"
#include "device_rational.hpp"
#include <algorithm>
#include <set>

namespace atlas::monodromy_weyl {
namespace {
using namespace sparse_json;

Q rational_power(Q base, Z exponent) {
    Q result = 1;
    while (exponent > 0) {
        if (mpz_odd_p(exponent.get_mpz_t())) result *= base;
        exponent >>= 1;
        if (exponent) base *= base;
    }
    return result;
}

// Ordered products u^a s^b x^i d^j, with [s,u]=u and [d_i,x_j]=delta_ij.
// After eliminating u the remaining parameter is central.
struct Monomial {
    Powers e;
    Z block, parameter, total;
};
struct Order {
    bool operator()(const Monomial& a, const Monomial& b) const {
        int c = cmp(a.block, b.block);
        if (c) return c < 0;
        c = cmp(a.parameter, b.parameter);
        if (c) return c < 0;
        c = cmp(a.total, b.total);
        if (c) return c < 0;
        for (size_t i = a.e.size(); i-- > 0;) {
            c = cmp(a.e[i], b.e[i]);
            if (c) return c > 0;
        }
        return false;
    }
};
using Poly = std::map<Monomial, Q, Order>;

bool divides(const Powers& a, const Powers& b) {
    for (size_t i = 0; i < a.size(); ++i) if (a[i] > b[i]) return false;
    return true;
}
Powers quotient(Powers a, const Powers& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] -= b[i];
    return a;
}
void add(Poly& p, Monomial m, const Q& c) {
    if (!c) return;
    auto [it, inserted] = p.try_emplace(std::move(m), c);
    if (!inserted) {
        it->second += c;
        if (!it->second) p.erase(it);
    }
}
struct Pair {
    Z filtration, degree;
    size_t i, j;
    bool operator<(const Pair& b) const {
        return std::tie(filtration, degree, j, i) < std::tie(b.filtration, b.degree, b.j, b.i);
    }
};
class Ring {
public:
    enum class Mode { Graph, Central, Taylor };
    size_t n;
    Mode mode;
    Z precision; // Taylor mode alone uses Q[s]/(s^precision).
    Row point;
    Ring(size_t width, Mode order, Z k = 0) : n(width), mode(order), precision(std::move(k)) {}
    Powers one() const { return Powers(2 + 2*n); }
    Monomial monomial(Powers e) const {
        Z total = 0, block = 0;
        for (size_t i = 0; i < e.size(); ++i) {
            total += e[i];
            if (i >= 2+n) block += e[i];
        }
        // In the graph order eliminate u, then give s priority over
        // total degree. After eliminating u this still orders D[s].
        Z parameter = e[1];
        if (mode == Mode::Taylor) {
            // Lowest Taylor order first, then eliminate derivatives. At
            // finite precision this is well ordered. A multiple killing
            // the leading term by truncation kills the whole row.
            parameter = block;
            block = -e[1];
        } else block = e[0];
        return {std::move(e), std::move(block), std::move(parameter), std::move(total)};
    }

    // Normal order d^p x^q by Leibniz, and s^a u^b = u^b(s+b)^a.
    // Expand only axes with a nontrivial commutation.
    void multiply(Poly& out, const Powers& left, const Monomial& right, const Q& scale) const {
        const Powers& r = right.e;
        if (mode == Mode::Taylor && left[1] + r[1] >= precision) return;
        Powers e = left;
        for (size_t j = 0; j < e.size(); ++j) e[j] += r[j];
        auto expand = [&](auto&& self, size_t i, const Q& coeff) -> void {
            while (i < n && (!left[2+n+i] || !r[2+i])) ++i;
            if (i == n) {
                add(out, monomial(e), coeff);
                if (left[1] && r[0]) {
                    Q c = coeff;
                    for (Z k = 1; k <= left[1]; ++k) {
                        --e[1];
                        c *= (left[1] - k + 1) * r[0];
                        c /= k;
                        add(out, monomial(e), c);
                    }
                    e[1] += left[1];
                }
                return;
            }
            self(self, i+1, coeff);
            const size_t x = 2+i, d = 2+n+i;
            const Z& bound = std::min(left[d], r[x]);
            Q c = coeff;
            for (Z k = 1; k <= bound; ++k) {
                --e[x]; --e[d];
                c *= (left[d] - k + 1) * (r[x] - k + 1);
                c /= k;
                self(self, i+1, c);
            }
            e[x] += bound;
            e[d] += bound;
        };
        expand(expand, 0, scale);
    }
    void multiple(Poly& out, const Powers& m, const Poly& p, const Q& c) const {
        for (const auto& [term, value] : p) multiply(out, m, term, c * value);
    }
    Poly normal_form(Poly p, const std::vector<Poly>& gs) const {
        Poly remainder;
        while (!p.empty()) {
            auto it = std::prev(p.end());
            const auto reducer = std::find_if(gs.begin(), gs.end(), [&](const Poly& g) {
                return divides(g.rbegin()->first.e, it->first.e);
            });
            if (reducer == gs.end()) {
                remainder.insert(p.extract(it));
            } else {
                auto m = quotient(it->first.e, reducer->rbegin()->first.e);
                const Q c = -it->second; // reducers are monic
                multiple(p, m, *reducer, c);
            }
        }
        return remainder;
    }
    // A unit in the coefficient of lowest Taylor degree remains a
    // unit after adjoining the higher, nilpotent differential terms.
    bool taylor_unit(const Poly& p) const {
        const auto& m = p.rbegin()->first;
        if (m.parameter != 0) return false;
        Q value = 0;
        for (auto it = p.rbegin(); it != p.rend() && it->first.block == m.block; ++it) {
            Q term = it->second;
            for (size_t j = 0; term && j < n; ++j)
                if (it->first.e[2+j]) term *= rational_power(point[j], it->first.e[2+j]);
            value += term;
        }
        return value != 0;
    }

    // Completed critical pairs give the Buchberger chain criterion in these
    // PBW algebras: commutation preserves the leading product and lowers
    // every correction term. Degree ordering is only a scheduling choice.
    std::vector<Poly> basis(std::vector<Poly> input) const {
        std::vector<Poly> gs;
        std::vector<std::vector<bool>> done;
        std::set<Pair> queue;
        auto append = [&](Poly p) {
            p = normal_form(std::move(p), gs);
            if (p.empty()) return false;
            if (mode == Mode::Taylor && p.rbegin()->first.block == 0 && taylor_unit(p)) {
                gs = {std::move(p)};
                return true;
            }
            const Q lc = p.rbegin()->second;
            if (lc != 1) for (auto& term : p) term.second /= lc;
            const size_t j = gs.size();
            const Powers& b = p.rbegin()->first.e;
            for (size_t i = 0; i < j; ++i) {
                const Powers& a = gs[i].rbegin()->first.e;
                Z deg = 0, fil = 0;
                for (size_t k = 0; k < a.size(); ++k) {
                    deg += std::max(a[k], b[k]);
                    // Graph generators have order one in (u,s,d).
                    // Process their low-order syzygies before expanding
                    // pairs that introduce higher differential orders.
                    if (mode == Mode::Graph && (k < 2 || k >= 2+n))
                        fil += std::max(a[k], b[k]);
                }
                queue.insert({std::move(fil), std::move(deg), i, j});
            }
            done.emplace_back(j, false);
            gs.push_back(std::move(p));
            return false;
        };
        for (auto& g : input) if (append(std::move(g))) return gs;
        while (!queue.empty()) {
            Pair pair = *queue.begin();
            queue.erase(queue.begin());
            const size_t i = pair.i, j = pair.j;
            Powers lcm = gs[i].rbegin()->first.e;
            const auto& b = gs[j].rbegin()->first.e;
            for (size_t k = 0; k < b.size(); ++k) lcm[k] = std::max(lcm[k], b[k]);
            auto finished = [&](size_t a, size_t b) { return done[std::max(a,b)][std::min(a,b)]; };
            bool redundant = false;
            for (size_t k = 0; k < gs.size(); ++k) {
                if (k != i && k != j && finished(i,k) && finished(j,k) &&
                    divides(gs[k].rbegin()->first.e, lcm)) {
                    redundant = true;
                    break;
                }
            }
            if (!redundant) {
                Poly s;
                multiple(s, quotient(lcm, gs[i].rbegin()->first.e), gs[i], 1);
                multiple(s, quotient(lcm, b), gs[j], -1);
                if (append(std::move(s))) return gs;
            }
            done[j][i] = true;
        }
        return gs;
    }
};
} // namespace

bool is_unit(const Terms& f, const Row& point) {
    Q value = 0;
    for (const auto& [e, c] : f) {
        Q term = c;
        for (size_t j = 0; term && j < point.size(); ++j)
            if (e[j]) term *= rational_power(point[j], e[j]);
        value += term;
    }
    return value != 0;
}

struct Annihilator::Data {
    size_t n;
    Poly f;
    std::vector<Poly> partials, operators;
    explicit Data(size_t width) : n(width), partials(width) {}

    // Change the ordering and, in Taylor mode, translate s to alpha + s.
    std::vector<Poly> reduced_generators(const Ring& ring, const Q& alpha = 0) const {
        std::vector<Poly> rows;
        auto convert = [&](const Poly& p) {
            Poly q;
            for (const auto& [m, coeff] : p) {
                if (ring.mode != Ring::Mode::Taylor || !m.e[1]) {
                    add(q, ring.monomial(m.e), coeff);
                    continue;
                }
                auto e = m.e;
                const Z& power = m.e[1];
                Q binomial = coeff;
                for (e[1] = 0; e[1] <= power && e[1] < ring.precision; ++e[1]) {
                    add(q, ring.monomial(e), binomial * rational_power(alpha, power - e[1]));
                    binomial *= power - e[1];
                    binomial /= e[1] + 1;
                }
            }
            if (!q.empty()) rows.push_back(std::move(q));
        };
        for (const auto& p : partials) convert(p);
        convert(f);
        for (const auto& p : operators) convert(p);
        return rows;
    }
};

Annihilator::Annihilator(const Terms& f, std::size_t width) : data(std::make_unique<Data>(width)) {
    Ring shift(width, Ring::Mode::Graph);
    std::vector<Poly> graph(width+1);
    auto e = shift.one();
    e[1] = 1;
    add(graph[0], shift.monomial(e), 1);
    for (size_t i = 0; i < width; ++i) {
        e = shift.one();
        e[2+width+i] = 1;
        add(graph[i+1], shift.monomial(e), 1);
    }
    // Eliminate u from <u f+s, d_i + u f_i> to obtain Ann_{D[s]} f^s.
    for (const auto& [powers, coeff] : f) {
        if (powers.size() != width) throw std::invalid_argument("Invalid b-function exponent width.");
        if (!coeff) continue;
        e = shift.one();
        std::copy(powers.begin(), powers.end(), e.begin()+2);
        add(data->f, shift.monomial(e), coeff);
        e[0] = 1;
        add(graph[0], shift.monomial(e), coeff);
        for (size_t i = 0; i < width; ++i) if (powers[i]) {
            --e[2+i];
            add(graph[i+1], shift.monomial(e), coeff*powers[i]);
            e[0] = 0;
            add(data->partials[i], shift.monomial(e), coeff*powers[i]);
            e[0] = 1;
            ++e[2+i];
        }
    }
    if (data->f.empty()) throw std::invalid_argument("Expected a nonzero polynomial for a local b-function.");
    auto gs = shift.basis(std::move(graph));
    std::sort(gs.begin(), gs.end(), [](const Poly& a, const Poly& b) {
        return Order{}(a.rbegin()->first, b.rbegin()->first);
    });
    // Keep a minimal set of leading monomials in the elimination ideal.
    // The resulting operators are still a Gröbner basis of the annihilator.
    for (auto& p : gs) {
        if (p.rbegin()->first.block != 0) break;
        if (std::none_of(data->operators.begin(), data->operators.end(), [&](const Poly& q) {
                return divides(q.rbegin()->first.e, p.rbegin()->first.e);
            })) data->operators.push_back(std::move(p));
    }
}

Annihilator::~Annihilator() = default;

namespace {
// The first dependent column among NF(1), NF(s), ... gives the
// monic generator of the intersection with Q[s]. Scale each equation
// independently before using the exact rational echelon backend.
Terms first_relation(const std::vector<Poly>& columns) {
    std::map<Monomial, std::pair<slong, Z>, Order> rows;
    for (const auto& p : columns) {
        for (const auto& [m, q] : p) {
            Z& den = rows.try_emplace(m, rows.size(), 1).first->second.second;
            mpz_lcm(den.get_mpz_t(), den.get_mpz_t(), q.get_den_mpz_t());
        }
    }
    const slong count = columns.size();
    if (rows.empty()) return {{Powers{0}, 1}};
    rational::Echelon reduced(rows.size(), count);
    fmpz_mat_t matrix;
    fmpz_mat_init(matrix, rows.size(), count);
    for (slong j = 0; j < count; ++j) {
        for (const auto& [m, q] : columns[j]) {
            const auto& [i, den] = rows.at(m);
            const Z value = (den / q.get_den()) * q.get_num();
            fmpz_set_mpz(fmpz_mat_entry(matrix, i, j), value.get_mpz_t());
        }
    }
    const slong rank = rational::rref(reduced.numerators, reduced.den, matrix);
    fmpz_mat_clear(matrix);
    if (rank == count) return {};
    // The rank equals the first nonpivot index. Multiplying any
    // dependence by s supplies all higher-degree dependences.
    Terms result{{Powers{rank}, 1}};
    Z den;
    fmpz_get_mpz(den.get_mpz_t(), reduced.den);
    for (slong i = 0; i < rank; ++i) {
        Z numerator;
        fmpz_get_mpz(numerator.get_mpz_t(), fmpz_mat_entry(reduced.numerators, i, rank));
        if (numerator) result.emplace(Powers{i}, -Q(numerator) / den);
    }
    return result;
}

} // namespace

Terms Annihilator::global_reduced_polynomial() const {
    Ring ring(data->n, Ring::Mode::Central);
    const auto gs = ring.basis(data->reduced_generators(ring));
    std::vector<Poly> columns;
    Poly p;
    add(p, ring.monomial(ring.one()), 1);
    auto s = ring.one();
    s[1] = 1;
    size_t next = 2;
    for (;;) {
        columns.push_back(ring.normal_form(std::move(p), gs));
        if (columns.size() == next || columns.back().empty()) {
            auto relation = first_relation(columns);
            if (!relation.empty()) return relation;
            next *= 2;
        }
        p.clear();
        ring.multiple(p, s, columns.back(), 1);
    }
}

Z Annihilator::local_reduced_multiplicity(const Q& alpha, const Row& point, const Z& bound) const {
    // At precision k in t=s-alpha the first local relation occurs at
    // min(k, multiplicity). Clearing a local denominator and reducing
    // that polynomial times t^j forces a derivative-free leading
    // layer nonzero at the point in at least one reducer. Lift only
    // if the precision is exhausted and we have no global bound yet.
    if (point.size() != data->n) throw std::invalid_argument("Invalid Bernstein point dimension.");
    for (Z k = 2; ; k *= 2) {
        if (bound > 0 && bound < k) k = bound;
        Ring ring(data->n, Ring::Mode::Taylor, k);
        ring.point = point;
        const auto gs = ring.basis(data->reduced_generators(ring, alpha));
        Z order = k;
        for (const auto& p : gs)
            if (p.rbegin()->first.e[1] < order && ring.taylor_unit(p))
                order = p.rbegin()->first.e[1];
        if (order < k || k == bound) return order;
    }
}

bool Annihilator::local_root(const Q& alpha) const {
    // This test is used at the origin for the eigenvalue check.
    if (data->f.begin()->first.total == 0) return false;
    return alpha == -1 || local_reduced_multiplicity(alpha, Row(data->n), 1) != 0;
}
} // namespace atlas::monodromy_weyl
