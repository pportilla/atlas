// Isolated critical points. Compute the formal Brieskorn lattice in
// a finite staircase and saturate using only the negative Laurent part.
#include "bernstein_lattice.hpp"
#include "device_rational.hpp"
#include "local_monomial.hpp"
#include "local_point_basis.hpp"
#include "device_matrix.hpp"
#include <flint/fmpq.h>
#include <flint/nmod.h>
#include <flint/nmod_poly.h>
#include <flint/nmod_poly_factor.h>
#include <flint/ulong_extras.h>
#include <memory>
#include <algorithm>
#include <iterator>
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
constexpr size_t max_variables = 12;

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

// Seek a sparse linear coordinate frame for a dense Taylor jet.
// In the substitution x_i -> x_i + a*x_j, the terms with x_j degree
// one have affine coefficients in a. Vote for rational cancellations
// there, but accept a shear only after expanding the entire jet.
void sparsify(Poly& f, size_t n) {
    Budget cost{40000};
    try {
        while (f.size() > 2*n+2 && f.rbegin()->first[0] <= 64) {
            using Shear = std::tuple<size_t,size_t,Q>;
            std::map<Shear,unsigned> votes;
            for (const auto& [e,c] : f) for (size_t i = 1; i <= n; ++i) if (e[i])
                for (size_t j = 1; j <= n; ++j) if (!e[j]) {
                    cost.spend(1);
                    Key m = e;
                    --m[i];
                    ++m[j];
                    auto it = f.find(m);
                    if (it != f.end()) ++votes[{i,j,-it->second/(c*e[i])}];
                }
            std::vector<std::pair<unsigned,Shear>> order;
            for (auto& [s,count] : votes) order.emplace_back(count,s);
            std::sort(order.rbegin(),order.rend());
            bool improved = false;
            for (const auto& candidate : order) {
                const auto& [i,j,a] = candidate.second;
                Poly transformed;
                for (const auto& [e,c] : f) {
                    Key m = e;
                    Q q = c;
                    for (;;) {
                        cost.charge(q,1);
                        add(transformed,m,q);
                        if (!m[i]) break;
                        q *= a*m[i];
                        --m[i];
                        ++m[j];
                        q /= e[i]-m[i];
                    }
                }
                if (transformed.size() >= f.size()) continue;
                f.swap(transformed);
                improved = true;
                break;
            }
            if (!improved) break;
        }
    } catch (const Declined&) {
        // Only completed invertible shears were applied.
    }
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
            // A dividing intermediate head with both smaller common
            // multiples gives a standard representation by the two
            // earlier pairs, including those omitted by the product test.
            if (std::any_of(rows.begin(),rows.end(),[&](const Relation& t) {
                return divides(t.head(),l) && common(t.head(),rows[i].head()) != l
                    && common(t.head(),rows[j].head()) != l;
            })) continue;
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
// Each relation also bounds how much degree can drop in passing
// to the next layer. Use the smaller of these two bounds.
class Coefficients {
    const Staircase& st;
    const Poly& f;
    Budget& cost;
    unsigned loss = 0;
    std::vector<std::map<Key,Vector>> table;
    Vector empty;

    // C_r(k) = [u^r] NF(x^k). Tails in the same layer have strictly
    // later local keys. Derivatives only request a lower layer.
    // These are shared subproblems for every column and precision.
    const Vector& coefficient(const Key& k, int r, unsigned depth) {
        const unsigned limit = st.cutoff+r*loss;
        if (k[0] >= limit) return empty;
        cost.spend(1);
        auto& layer = table[r];
        auto found = layer.find(k);
        if (found != layer.end()) return found->second;
        if (depth > 384 || layer.size() > 90000) throw Declined{};
        Vector result;
        auto b = st.basis.find(k);
        if (b != st.basis.end()) {
            if (!r) result.emplace(b->second,1);
        } else {
            const auto* row = st.divisor(k);
            if (!row) throw std::logic_error("Missing gradient reduction.");
            auto shift = difference(k,row->head());
            auto accumulate = [&](const Vector& v, const Q& c) {
                if (v.empty()) return;
                cost.charge(c,v.size());
                for (const auto& [j,a] : v) add(result,j,c*a);
            };
            for (auto it = std::next(row->g.begin()); it != row->g.end(); ++it) {
                const auto& [e,c] = *it;
                if (e[0] + shift[0] >= limit) break;
                accumulate(coefficient(sum(e,shift),r,depth+1),-c);
            }
            // x^shift g = u sum_i partial_i(x^shift h_i) in the
            // Brieskorn quotient. Differentiate the shift as well.
            if (r) for (size_t i = 0; i < row->h.size(); ++i)
                for (const auto& [e,c] : row->h[i]) {
                    if (e[0] + shift[0] >= limit-loss+1) break;
                    const unsigned power = e[i+1]+shift[i+1];
                    if (!power) continue;
                    auto m = sum(e,shift);
                    --m[0];
                    --m[i+1];
                    accumulate(coefficient(m,r-1,depth+1),c*power);
                }
        }
        return layer.emplace(k,std::move(result)).first->second;
    }
public:
    Coefficients(const Staircase& st, const Poly& f, Budget& cost)
        : st(st), f(f), cost(cost), table(max_layers+1) {
        for (const auto& row : st.rows) for (const auto& h : row.h) if (!h.empty()) {
            unsigned d = row.head()[0]+1;
            unsigned a = h.begin()->first[0];
            if (d > a) loss = std::max(loss,d-a);
        }
        loss = std::min(loss,st.cutoff+1);
    }

    // Keys encode (u power, basis index) in blocks of mu.
    void extend(Space& A, int r) {
        const int offset = r*static_cast<int>(st.basis.size());
        for (const auto& [m,j] : st.basis) for (const auto& [k,c] : f) {
            if (m[0]+k[0] >= st.cutoff+r*loss) break;
            const auto& v = coefficient(sum(k,m),r,0);
            cost.charge(c,v.size());
            for (const auto& [i,a] : v) add(A[j],offset+i,c*a);
        }
    }
};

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
    Coefficients columns(st,f,cost);
    int precision = -1;
    for (;;) {
        int depth = 0;
        for (const auto& row : W)
            depth = std::max(depth,(-row.begin()->first+mu-1)/mu);
        if (depth >= static_cast<int>(max_layers)) throw Declined{};
        while (depth+1 > precision) columns.extend(A,++precision);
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

// The reduced roots are rational in (-n,0). A denominator h is
// the order of an eigenvalue on the integral Milnor cohomology,
// so phi(h) <= mu. For mu <= 256, h has at most four distinct prime
// divisors (phi(2*3*5*7*11) = 480) and h/phi(h) <= 35/8.
// Thus both numerator and denominator have size <= 53*mu for n <= 12.
// One prime greater than twice the square of this bound separates all
// roots, provided the entries of the residue are integral at that prime.
struct ModularMatrix {
    nmod_mat_t data;
    ModularMatrix(int size, ulong p) { nmod_mat_init(data,size,size,p); }
    ~ModularMatrix() { nmod_mat_clear(data); }
    ModularMatrix(const ModularMatrix&) = delete;
    ModularMatrix& operator=(const ModularMatrix&) = delete;
};

Q lift(ulong a, ulong p) {
    fmpz_t b, m;
    fmpz_init_set_ui(b,a);
    fmpz_init_set_ui(m,p);
    fmpq_t r;
    fmpq_init(r);
    const bool ok = fmpq_reconstruct_fmpz(r,b,m);
    Q q;
    if (ok) fmpq_get_mpq(q.get_mpq_t(),r);
    fmpq_clear(r);
    fmpz_clear(m);
    fmpz_clear(b);
    if (!ok || q >= 0) throw std::logic_error("Failed to reconstruct a negative Brieskorn eigenvalue.");
    return q;
}

// Given the algebraic multiplicity, the largest Jordan block size
// is the first j with dim ker((T-a)^j) equal to that number.
// Compute inverse images by adjoining columns for the previous space
// K. Each kernel of [T-a | K] projects injectively to the first block.
int block_length(const Space& columns, const Q& a, int multiplicity) {
    const int n = static_cast<int>(columns.size());
    Space N = columns;
    for (int j = 0; j < n; ++j) add(N[j],j,-a);
    std::vector<Z> d(n,1);
    for (int j = 0; j < n; ++j) for (const auto& [i,c] : N[j]) d[i] = lcm(d[i],c.get_den());
    Space K;
    for (int order = 1; order <= multiplicity; ++order) {
        const int width = n+static_cast<int>(K.size());
        IntegerMatrix matrix(n,width), kernel(width,width);
        for (int j = 0; j < n; ++j) for (const auto& [i,c] : N[j])
            matrix.put(i,j,c.get_num()*(d[i]/c.get_den()));
        for (int j = n; j < width; ++j) for (const auto& [i,c] : K[j-n])
            matrix.put(i,j,c.get_num()*d[i]);
        int r = rational::nullspace(kernel.data,matrix.data);
        if (r == multiplicity) return order;
        if (r <= static_cast<int>(K.size()) || r > multiplicity) break;
        K.assign(r,{});
        for (int j = 0; j < r; ++j) for (int i = 0; i < n; ++i) {
            Z c;
            fmpz_get_mpz(c.get_mpz_t(),fmpz_mat_entry(kernel.data,i,j));
            if (c) K[j].emplace(i,std::move(c));
        }
    }
    throw std::logic_error("The Brieskorn blocks disagree with the characteristic polynomial.");
}

// Interpolate the characteristic polynomial over the prime field.
// All entries in the batch share the same residue and only their
// diagonals vary.
std::map<ulong,int> eigenvalues(const ModularMatrix& matrix, int n, ulong p) {
    std::vector<ulong> xs, ys;
    std::vector<std::unique_ptr<ModularMatrix>> store;
    for (int start = 0; start <= n; start += 32) {
        std::vector<const nmod_mat_struct*> batch;
        for (int i = start; i <= n && i < start+32; ++i) {
            if (batch.size() == store.size()) store.push_back(std::make_unique<ModularMatrix>(n,p));
            auto& m = store[batch.size()]->data;
            nmod_mat_set(m,matrix.data);
            for (int j = 0; j < n; ++j) {
                auto& v = nmod_mat_entry(m,j,j);
                v = nmod_sub(v,i,m->mod);
            }
            xs.push_back(i);
            batch.push_back(m);
        }
        auto values = modular::dets(batch);
        ys.insert(ys.end(),values.begin(),values.end());
    }
    nmod_poly_t poly;
    nmod_poly_init(poly,p);
    nmod_poly_interpolate_nmod_vec(poly,xs.data(),ys.data(),n+1);
    nmod_poly_factor_t factors;
    nmod_poly_factor_init(factors);
    nmod_poly_roots(factors,poly,1);
    std::map<ulong,int> out;
    int count = 0;
    for (slong i = 0; i < factors->num; ++i) {
        const auto* linear = factors->p + i;
        ulong a = nmod_div(nmod_neg(nmod_poly_get_coeff_ui(linear,0),poly->mod),
                           nmod_poly_get_coeff_ui(linear,1),poly->mod);
        out[a] = factors->exp[i];
        count += factors->exp[i];
    }
    nmod_poly_factor_clear(factors);
    nmod_poly_clear(poly);
    if (count != n) throw std::logic_error("Expected a split Brieskorn characteristic polynomial.");
    return out;
}

RootOrders polynomial(const Space& columns) {
    static_assert(max_mu <= 256 && max_variables <= 12);
    int n = static_cast<int>(columns.size());
    Z d = 1;
    for (const auto& v : columns) for (const auto& [i,c] : v) d = lcm(d,c.get_den());
    ulong p = 2UL*53*53*n*n;
    do {
        p = n_nextprime(p,1);
    } while (mpz_divisible_ui_p(d.get_mpz_t(),p));

    ModularMatrix matrix(n,p);
    for (int j = 0; j < n; ++j) for (const auto& [i,c] : columns[j])
        nmod_mat_entry(matrix.data,i,j) = nmod_div(mpz_fdiv_ui(c.get_num_mpz_t(),p),
            mpz_fdiv_ui(c.get_den_mpz_t(),p),matrix.data->mod);
    RootOrders orders;
    for (const auto& [a,m] : eigenvalues(matrix,n,p)) {
        auto q = lift(a,p);
        int e = m;
        if (m > 1) {
            // Reduction can increase nullity. Nullity one therefore
            // certifies a single Jordan block already over QQ.
            ModularMatrix shifted(n,p);
            nmod_mat_set(shifted.data,matrix.data);
            for (int j = 0; j < n; ++j) {
                auto& v = nmod_mat_entry(shifted.data,j,j);
                v = nmod_sub(v,a,shifted.data->mod);
            }
            if (modular::rank(shifted.data) != n-1) e = block_length(columns,q,m);
        }
        orders.emplace(q,e);
    }
    ++orders[-1];
    return orders;
}
} // namespace

std::optional<RootOrders> isolated_roots(const Terms& input, const Row& point) {
    if (point.size() < 2 || point.size() > max_variables || input.size() > 4096) return std::nullopt;
    try {
        auto f = centred_jet(input,point);
        sparsify(f,point.size());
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
