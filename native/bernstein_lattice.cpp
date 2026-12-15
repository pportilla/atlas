// Isolated critical points. Compute the formal Brieskorn lattice in
// a finite staircase and saturate using only the negative Laurent part.
#include "bernstein_lattice.hpp"
#include "device_rational.hpp"
#include "local_monomial.hpp"
#include "local_point_basis.hpp"
#include "primary_decomposition.hpp"
#include <flint/fmpz_poly.h>
#include <algorithm>
#include <cstdint>
#include <set>
#include <tuple>

namespace atlas::bernstein {
namespace {
using namespace sparse_json;

struct Declined {};
constexpr unsigned max_cap = 64;
constexpr unsigned max_layers = 8;
constexpr unsigned max_degree = (max_cap + 1) * (max_layers + 1);
constexpr int max_mu = 256;

// Increasing degree first, with an additive lexicographic tie break.
// Coordinate zero caches the total degree throughout. Wide exponents
// are compared with the precision bound before conversion.
using Key = std::vector<std::uint16_t>;
using Poly = std::map<Key, Q>;
using Vector = std::map<int, Q>;
using Space = std::vector<Vector>;

struct Budget {
    size_t left;
    void spend(size_t count) {
        if (count > left) throw Declined{};
        left -= count;
    }
    void charge(const Q& c, size_t count) {
        const size_t words = mpz_size(c.get_num_mpz_t()) + mpz_size(c.get_den_mpz_t());
        if (words > 2500) throw Declined{};
        spend((1 + words / 4) * count);
    }
};

template<class T> void add(std::map<T, Q>& p, const T& e, const Q& c) {
    if (!c) return;
    auto& a = p[e];
    a += c;
    if (!a) p.erase(e);
}

Key sum(Key a, const Key& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
    return a;
}
Key difference(Key a, const Key& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] -= b[i];
    return a;
}
bool divides(const Key& a, const Key& b) {
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] > b[i]) return false;
    return true;
}
Key common(Key a, const Key& b) {
    for (size_t i = 1; i < a.size(); ++i) {
        if (a[i] >= b[i]) continue;
        a[0] += b[i] - a[i];
        a[i] = b[i];
    }
    return a;
}

void multiple(Poly& p, const Poly& g, const Key& shift, const Q& c, unsigned limit, Budget& cost) {
    if (g.empty() || shift[0] + g.begin()->first[0] >= limit) return;
    cost.charge(c, g.size());
    for (const auto& [e,q] : g) {
        if (shift[0] + e[0] >= limit) break;
        add(p, sum(e,shift), c*q);
    }
}

Poly centred_jet(const Terms& input, const Row& point) {
    Terms centred;
    const Terms* f = &input;
    if (std::any_of(point.begin(), point.end(), [](const Q& q) { return q != 0; })) {
        size_t terms = 0;
        for (const auto& [e,c] : input) {
            size_t count = 1;
            for (size_t i = 0; i < e.size(); ++i) if (point[i]) {
                if (e[i] > 160) throw Declined{};
                count *= e[i].get_ui() + 1;
                if (count > 10000) throw Declined{};
            }
            terms += count;
            if (terms > 10000) throw Declined{};
        }
        auto jet = local::bounded_ideal_jet(input, point, max_degree + 1);
        if (!jet) throw Declined{};
        centred = std::move(*jet);
        f = &centred;
    }
    Poly out;
    for (const auto& [e,c] : *f) {
        const Z d = local::total_degree(e);
        if (d > max_degree) continue;
        Key k(1, d.get_ui());
        for (const auto& a : e) k.push_back(a.get_ui());
        out.emplace(std::move(k),c);
    }
    if (out.empty() || out.begin()->first[0] < 2) throw Declined{};
    return out;
}

std::vector<Poly> gradient(const Poly& f, size_t n) {
    std::vector<Poly> df(n);
    std::vector<bool> axes(n);
    for (const auto& [e,c] : f) for (size_t i = 0; i < n; ++i) if (e[i+1]) {
        Key m = e;
        --m[0];
        --m[i+1];
        df[i].emplace(m,c * e[i+1]);
        if (m[0] <= max_cap) for (size_t j = 0; j < n; ++j)
            if (m[0] == m[j+1]) axes[j] = true;
    }
    // A missing pure monomial leaves an entire axis in the truncated
    // critical locus. The staircase cannot close at this precision.
    for (size_t i = 0; i < n; ++i)
        if (!axes[i] || df[i].empty()) throw Declined{};
    return df;
}

// Store a relation g = sum h_i f_i. Keeping the multipliers makes
// the same reducers valid after replacing f_i by f_i - u partial_i.
struct Relation {
    Poly g;
    std::vector<Poly> h;
    explicit Relation(size_t n) : h(n) {}
    const Key& head() const { return g.begin()->first; }

    void include(const Relation& row, const Key& shift, const Q& c, unsigned limit, Budget& cost) {
        multiple(g,row.g,shift,c,limit,cost);
        for (size_t i = 0; i < h.size(); ++i)
            multiple(h[i],row.h[i],shift,c,limit,cost);
    }
    void monic() {
        const Q c = g.begin()->second;
        if (c == 1) return;
        for (auto& [e,q] : g) q /= c;
        for (auto& p : h) for (auto& [e,q] : p) q /= c;
    }
};

struct Staircase {
    std::vector<Relation> rows;
    std::map<Key,int> basis;
    unsigned cutoff = 0;

    const Relation* divisor(const Key& k) const {
        for (const auto& r : rows) if (divides(r.head(),k)) return &r;
        return nullptr;
    }

    bool build(const std::vector<Poly>& df, unsigned cap, Budget& cost) {
        const size_t n = df.size();
        const Key unit(n+1);
        using Pair = std::tuple<Key,size_t,size_t>;
        std::set<Pair> pairs;
        rows.clear();
        auto insert = [&](Relation r) {
            while (!r.g.empty()) {
                const auto* reducer = divisor(r.head());
                if (!reducer) break;
                const Q c = -r.g.begin()->second;
                r.include(*reducer,difference(r.head(),reducer->head()),c,cap+1,cost);
            }
            if (r.g.empty()) return;
            r.monic();
            for (size_t j = 0; j < rows.size(); ++j) {
                Key l = common(r.head(),rows[j].head());
                if (l[0] <= cap && l[0] < r.head()[0]+rows[j].head()[0])
                    pairs.emplace(std::move(l),j,rows.size());
            }
            if (rows.size() >= 180) throw Declined{};
            rows.push_back(std::move(r));
        };
        for (size_t i = 0; i < n; ++i) {
            Relation r(n);
            r.h[i].emplace(unit,1);
            multiple(r.g,df[i],unit,1,cap+1,cost);
            insert(std::move(r));
        }
        while (!pairs.empty()) {
            auto [l,i,j] = *pairs.begin();
            pairs.erase(pairs.begin());
            Relation r(n);
            r.include(rows[i],difference(l,rows[i].head()),1,cap+1,cost);
            r.include(rows[j],difference(l,rows[j].head()),-1,cap+1,cost);
            insert(std::move(r));
        }

        // If every monomial of degree cap reduces, Nakayama gives
        // m^cap inside the full local Jacobian ideal. Thus this
        // finite standard basis determines the entire local quotient.
        basis.clear();
        std::set<Key> todo{unit};
        while (!todo.empty()) {
            auto k = *todo.begin();
            todo.erase(todo.begin());
            if (divisor(k)) continue;
            if (k[0] == cap) return false;
            if (basis.size() == max_mu) throw Declined{};
            basis.emplace(k,static_cast<int>(basis.size()));
            cutoff = k[0]+1;
            ++k[0];
            for (size_t i = 1; i <= n; ++i) {
                ++k[i];
                todo.insert(k);
                --k[i];
            }
        }
        // Restore the exact tails needed in the higher u layers.
        for (auto& r : rows) {
            Poly g;
            for (size_t i = 0; i < n; ++i) for (const auto& [e,c] : r.h[i])
                multiple(g,df[i],e,c,max_degree,cost);
            if (g.empty() || g.begin()->first != r.head() || g.begin()->second != 1)
                throw std::logic_error("The lifted gradient relation lost its initial term.");
            r.g.swap(g);
        }
        return true;
    }
};

// If m^D is in the gradient ideal, m^(D+r(D+1)) vanishes modulo
// u^(r+1). Indeed the gradient multipliers can start in degree
// r(D+1), and the divergence drops that order by at most one.
// The returned keys encode (u power, basis index) in blocks of mu.
Vector normal_form(const Staircase& st, const Poly& f, const Key& factor, int layers, Budget& cost) {
    Vector out;
    const int mu = static_cast<int>(st.basis.size());
    const unsigned step = st.cutoff+1;
    unsigned limit = (layers+1)*step-1;
    Poly p;
    multiple(p,f,factor,1,limit,cost);
    for (int j = 0; j <= layers && !p.empty(); ++j) {
        limit = (layers+1-j)*step-1;
        Poly next;
        while (!p.empty()) {
            auto k = p.begin()->first;
            Q c = p.begin()->second;
            auto basis = st.basis.find(k);
            if (basis != st.basis.end()) {
                out.emplace(j*mu+basis->second,std::move(c));
                p.erase(p.begin());
                continue;
            }
            const auto* r = st.divisor(k);
            if (!r) throw std::logic_error("Missing gradient reduction.");
            auto shift = difference(k,r->head());
            multiple(p,r->g,shift,-c,limit,cost);
            if (j == layers) continue;
            // x^shift g = u sum_i partial_i(x^shift h_i) in the
            // Brieskorn quotient. Differentiate the shift as well.
            for (size_t i = 0; i < r->h.size(); ++i) {
                cost.charge(c,r->h[i].size());
                for (const auto& [e,a] : r->h[i]) {
                    if (e[0] + shift[0] >= limit-step+1) break;
                    const unsigned power = e[i+1]+shift[i+1];
                    if (!power) continue;
                    auto b = sum(e,shift);
                    --b[0];
                    --b[i+1];
                    add(next,b,c*a*power);
                }
            }
        }
        p.swap(next);
    }
    return out;
}

struct IntegerMatrix {
    fmpz_mat_t data;
    IntegerMatrix(slong r, slong c) { fmpz_mat_init(data,r,c); }
    ~IntegerMatrix() { fmpz_mat_clear(data); }
    IntegerMatrix(const IntegerMatrix&) = delete;
    IntegerMatrix& operator=(const IntegerMatrix&) = delete;
    void put(int i, int j, const Z& z) { fmpz_set_mpz(fmpz_mat_entry(data,i,j),z.get_mpz_t()); }
};

// Row space of finitely many principal parts. Keep the labels of
// the Laurent coefficients, including gaps and negative indices.
Space span(const Space& generators, Budget& cost) {
    std::map<int,int> columns;
    for (const auto& row : generators) for (const auto& [i,c] : row) columns.emplace(i,0);
    if (columns.empty()) return {};
    if (generators.size() > 900 || columns.size() > 800) throw Declined{};
    int index = 0;
    for (auto& [k,j] : columns) j = index++;
    IntegerMatrix matrix(generators.size(),columns.size());
    int i = 0;
    for (const auto& row : generators) {
        Z d = 1;
        for (const auto& [k,c] : row) d = lcm(d,c.get_den());
        for (const auto& [k,c] : row) matrix.put(i,columns.at(k),c.get_num()*(d/c.get_den()));
        ++i;
    }
    rational::Echelon reduced(generators.size(),columns.size());
    const int rank = rational::rref(reduced.numerators,reduced.den,matrix.data);
    Z d;
    fmpz_get_mpz(d.get_mpz_t(),reduced.den);
    Space basis(rank);
    for (i = 0; i < rank; ++i) for (const auto& [k,j] : columns) {
        const auto* a = fmpz_mat_entry(reduced.numerators,i,j);
        if (fmpz_is_zero(a)) continue;
        Z z;
        fmpz_get_mpz(z.get_mpz_t(),a);
        Q q(z,d);
        q.canonicalize();
        cost.charge(q,1);
        basis[i].emplace(k,std::move(q));
    }
    return basis;
}

// A encodes multiplication by t on the constant basis vectors.
// On a series the action of -partial_t t is -u^(-1) A - u d/du.
// Only terms through exponent zero are needed.
Vector action(const Space& A, const Vector& v, Budget& cost) {
    Vector out;
    const int mu = static_cast<int>(A.size());
    for (const auto& [k,c] : v) {
        const int exponent = k >= 0 ? 0 : -((-k+mu-1)/mu);
        const auto& column = A.at(k-exponent*mu);
        cost.charge(c,column.size());
        add(out,k,-exponent*c);
        for (const auto& [j,a] : column) {
            const int index = j+(exponent-1)*mu;
            if (index >= mu) break;
            add(out,index,-a*c);
        }
    }
    return out;
}

// L^sat = L + W with W the negative powers. If W is in reduced
// echelon form, so is uW. Remove the pivots of uW from the pivots
// of W and the constant basis to obtain representatives modulo uL^sat.
Space residue(const Space& W, const Space& A, Budget& cost) {
    const int mu = static_cast<int>(A.size());
    std::map<int,Vector> pivots;
    for (int i = 0; i < mu; ++i) pivots[i] = {{i,1}};
    for (const auto& v : W) pivots.emplace(v.begin()->first,v);
    for (const auto& v : W) {
        if (!pivots.erase(v.begin()->first+mu))
            throw std::logic_error("Brieskorn saturation failed the lattice inclusion.");
    }
    Space out;
    for (const auto& [i,v] : pivots) {
        Vector w = action(A,v,cost);
        for (const auto& row : W) {
            const auto j = w.find(row.begin()->first+mu);
            if (j == w.end()) continue;
            const Q q = -j->second;
            cost.charge(q,row.size());
            for (const auto& [k,a] : row) add(w,k+mu,q*a);
        }
        Vector image;
        int j = 0;
        for (const auto& [k,b] : pivots) {
            auto it = w.find(k);
            if (it != w.end()) {
                Q q = it->second;
                image.emplace(j,q);
                for (const auto& [t,a] : b) add(w,t,-q*a);
            }
            ++j;
        }
        if (!w.empty()) throw std::logic_error("The saturated relation has a nonzero remainder.");
        out.push_back(std::move(image));
    }
    return out;
}

Space saturate(const Staircase& st, const Poly& f, Budget& cost) {
    const int mu = static_cast<int>(st.basis.size());
    Space A(mu), W;
    int precision = 0;
    for (;;) {
        int depth = 0;
        for (const auto& row : W)
            depth = std::max(depth,(-row.begin()->first+mu-1)/mu);
        if (depth >= static_cast<int>(max_layers)) throw Declined{};
        if (depth+1 > precision) {
            precision = depth+1;
            for (const auto& [k,i] : st.basis) A[i] = normal_form(st,f,k,precision,cost);
        }
        // Positive powers from L have no negative image. Once the
        // images of the constants were included, only W is needed.
        Space next = W;
        auto include = [&](const Vector& v) {
            Vector image = action(A,v,cost);
            image.erase(image.lower_bound(0),image.end());
            if (!image.empty()) next.push_back(std::move(image));
        };
        if (W.empty()) {
            for (int i = 0; i < mu; ++i) include({{i,1}});
        } else {
            for (const auto& v : W) include(v);
        }
        if (next.size() == W.size()) break;
        next = span(next,cost);
        if (next.size() == W.size()) break;
        W.swap(next);
    }
    return residue(W,A,cost);
}

// Malgrange's reduced polynomial is the minimal polynomial of this
// residue. Clear one scalar denominator before using integer minpoly.
// Scale the polynomial back to QQ before factoring. Individual entries
// of the residue can have far larger denominators than its eigenvalues.
RootOrders polynomial(const Space& columns) {
    Z d = 1;
    for (const auto& v : columns) for (const auto& [i,c] : v) d = lcm(d,c.get_den());
    if (mpz_sizeinbase(d.get_mpz_t(),2)*columns.size() > 150000) throw Declined{};
    IntegerMatrix matrix(columns.size(),columns.size());
    for (size_t j = 0; j < columns.size(); ++j)
        for (const auto& [i,c] : columns[j])
            matrix.put(i,j,c.get_num()*(d/c.get_den()));
    fmpz_poly_t p;
    fmpz_poly_init(p);
    fmpz_mat_minpoly(p,matrix.data);
    Terms minimal;
    Z scale = 1;
    for (slong i = fmpz_poly_degree(p); i >= 0; --i) {
        Z c;
        fmpz_get_mpz(c.get_mpz_t(),fmpz_poly_get_coeff_ptr(p,i));
        if (c) minimal.emplace(Powers{i},Q(c)/scale);
        scale *= d;
    }
    fmpz_poly_clear(p);
    RootOrders orders;
    for (const auto& [factor,power] : primary::factors(minimal,1)) {
        if (factor.empty() || factor.rbegin()->first != Powers{1} || !factor.count(Powers{0}))
            throw std::logic_error("Expected nonzero rational roots of the saturated residue.");
        const Q root = -factor.at(Powers{0}) / factor.rbegin()->second;
        if (root >= 0) throw std::logic_error("Expected negative roots of the saturated residue.");
        orders.emplace(root,power);
    }
    ++orders[-1];
    return orders;
}
} // namespace

std::optional<RootOrders> isolated_roots(const Terms& input, const Row& point) {
    if (point.size() < 2 || point.size() > 12 || input.size() > 4096) return std::nullopt;
    try {
        const auto f = centred_jet(input,point);
        const auto df = gradient(f,point.size());
        Staircase st;
        Budget basis_cost{240000}, series_cost{3500000};
        for (unsigned cap = 8; cap <= max_cap; cap *= 2) {
            if (st.build(df,cap,basis_cost))
                return polynomial(saturate(st,f,series_cost));
        }
    } catch (const Declined&) {
        // The budgets only choose between exact methods.
    }
    return std::nullopt;
}

} // namespace atlas::bernstein
