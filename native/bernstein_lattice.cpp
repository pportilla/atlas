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
#include <utility>
#include <algorithm>
#include <iterator>
#include <limits>
#include <cstdint>
#include <set>
#include <tuple>

namespace atlas::bernstein {
namespace {
using namespace sparse_json;

struct Declined {};
constexpr unsigned max_cap = 64;
constexpr unsigned max_layers = 8;
constexpr unsigned max_weight = 8;
constexpr unsigned max_degree = (max_cap + max_weight) * (max_layers + 1);
static_assert(max_weight * max_degree < 65536);
constexpr int max_piece = 4096;
constexpr int max_mu = 65536;
constexpr size_t max_variables = 12;

// Increasing degree first, with an additive lexicographic tie break.
// Coordinate zero caches the degree for the current weights. Wide exponents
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
Key common(Key a, const Key& b, const Key& weights) {
    for (size_t i = 1; i < a.size(); ++i) {
        if (a[i] >= b[i]) continue;
        a[0] += (b[i] - a[i])*weights[i];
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

// A coordinate axis must occur in the initial monomial support of
// the gradient ideal for the staircase to close. Estimate its length
// from the first pure power on that axis among the partials. This
// affects ordering only. Check closure from scratch in either grading.
std::optional<Key> balance(Poly& f, size_t n) {
    Key weights(n+1);
    unsigned longest = 0;
    for (size_t j = 1; j <= n; ++j) {
        for (const auto& [e,c] : f) if (e[0] <= e[j]+1) {
            weights[j] = e[0];
            break;
        }
        if (!weights[j]) return {};
        longest = std::max<unsigned>(longest,weights[j]);
    }
    bool changed = false;
    for (size_t j = 1; j <= n; ++j) {
        const unsigned d = weights[j];
        weights[j] = std::min(max_weight,(longest+d-1)/d);
        changed |= weights[j] > 1;
    }
    if (!changed) return {};
    Poly reordered;
    for (const auto& [e,c] : f) {
        Key m = e;
        m[0] = 0;
        for (size_t j = 1; j <= n; ++j) m[0] += weights[j]*m[j];
        reordered.emplace(std::move(m),c);
    }
    f.swap(reordered);
    return weights;
}

std::vector<Poly> gradient(const Poly& f, const Key& weights) {
    const size_t n = weights.size()-1;
    std::vector<Poly> df(n);
    std::vector<bool> axes(n);
    for (const auto& [e,c] : f) for (size_t i = 0; i < n; ++i) if (e[i+1]) {
        Key m = e;
        m[0] -= weights[i+1];
        --m[i+1];
        df[i].emplace(m,c * e[i+1]);
        if (m[0] <= max_cap) for (size_t j = 0; j < n; ++j)
            if (m[0] == m[j+1]*weights[j+1]) axes[j] = true;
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
    const Key& weights;
    unsigned sum_weights = 0;
    explicit Staircase(const Key& w) : weights(w) {
        for (size_t i = 1; i < w.size(); ++i) sum_weights += w[i];
    }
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
                Key l = common(r.head(),rows[j].head(),weights);
                if (l[0] <= cap && l[0] < r.head()[0]+rows[j].head()[0])
                    pairs.emplace(std::move(l),j,rows.size());
            }
            if (rows.size() >= 256) throw Declined{};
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
                return divides(t.head(),l) && common(t.head(),rows[i].head(),weights) != l
                    && common(t.head(),rows[j].head(),weights) != l;
            })) continue;
            Relation r(n);
            r.include(rows[i],difference(l,rows[i].head()),1,cap+1,cost);
            r.include(rows[j],difference(l,rows[j].head()),-1,cap+1,cost);
            insert(std::move(r));
        }

        // A missing pure head leaves an unbounded staircase in this
        // jet. Detect it before visiting a potentially large border.
        for (size_t i = 1; i <= n; ++i)
            if (std::none_of(rows.begin(),rows.end(),[&](const Relation& r) {
                    return r.head()[0] == r.head()[i]*weights[i];
                })) return false;

        // Visit the full border, which can jump across cap in a
        // weighted grading. If every standard monomial has weight
        // below cap then all higher terms reduce in the completion.
        basis.clear();
        std::set<Key> todo{unit};
        while (!todo.empty()) {
            auto k = *todo.begin();
            todo.erase(todo.begin());
            if (divisor(k)) continue;
            if (k[0] >= cap) return false;
            if (basis.size() == max_mu) throw Declined{};
            basis.emplace(k,static_cast<int>(basis.size()));
            cutoff = k[0]+1;
            for (size_t i = 1; i <= n; ++i) {
                k[0] += weights[i];
                ++k[i];
                todo.insert(k);
                --k[i];
                k[0] -= weights[i];
            }
        }
        lift(df,cost);
        return true;
    }

    // If the lowest homogeneous pieces of the gradients are a
    // regular sequence, compute the staircase once without any
    // higher tails. Lift the homogeneous relations only afterwards.
    bool homogeneous_staircase(const std::vector<Poly>& df, Budget& cost) {
        unsigned cap = 1;
        size_t length = 1;
        std::vector<Poly> initial(df.size());
        std::vector<bool> axes(df.size());
        for (size_t i = 0; i < df.size(); ++i) {
            unsigned d = df[i].begin()->first[0];
            cap += d-1;
            length *= d;
            if (cap > max_cap || length > max_mu) return false;
            for (const auto& [e,c] : df[i]) {
                if (e[0] != d) break;
                initial[i].emplace(e,c);
                for (size_t j = 0; j < df.size(); ++j)
                    if (e[j+1] == d) axes[j] = true;
            }
        }
        if (std::find(axes.begin(),axes.end(),false) != axes.end()) return false;
        if (!build(initial,cap,cost)) return false;
        if (basis.size() != length)
            throw std::logic_error("Unexpected length for a complete intersection of gradients.");
        if (df != initial) lift(df,cost);
        return true;
    }

    void lift(const std::vector<Poly>& df, Budget& cost) {
        const auto n = df.size();
        // Restore the exact tails needed in the higher u layers.
        for (auto& r : rows) {
            Poly g;
            for (size_t i = 0; i < n; ++i) for (const auto& [e,c] : r.h[i])
                multiple(g,df[i],e,c,max_degree,cost);
            if (g.empty() || g.begin()->first != r.head() || g.begin()->second != 1)
                throw std::logic_error("The lifted gradient relation lost its initial term.");
            r.g.swap(g);
        }
    }
};

// In a relation with head weight d, each divergence term from h_i
// lowers the weight by at most d + w_i - ord_w(h_i). At a fixed
// u layer the other rewrites increase the local monomial order.
// This bounds all input weights that can reach a standard monomial.
class Coefficients {
    const Staircase& st;
    const Poly& f;
    Budget& cost;
    unsigned loss = 0;
    std::vector<std::map<Key,Vector>> table;
    Vector empty;
    std::vector<int> computed;

    // Keep reduction continuations on an explicit stack. Even a
    // moderate jet may have thousands of successive same-layer
    // rewrites. The leading order increases strictly in such a
    // rewrite and a derivative always moves to a smaller layer.
    struct Frame {
        const Relation& row;
        Key shift;
        int layer;
        unsigned limit;
        Vector* result;
        Q weight;
        Poly::const_iterator pos;
        size_t derivative = 0;

        Frame(const Relation& row, Key shift, int r, unsigned limit, Vector* result, Q weight)
            : row(row), shift(std::move(shift)), layer(r), limit(limit),
              result(result), weight(std::move(weight)), pos(std::next(row.g.begin())) {}

        bool next(Key& k, int& r, Q& c, unsigned loss, const Key& weights) {
            if (!derivative) {
                if (pos != row.g.end() && pos->first[0] + shift[0] < limit) {
                    k = sum(pos->first,shift);
                    c = -pos->second;
                    r = layer;
                    ++pos;
                    return true;
                }
                if (!layer) return false;
                derivative = 1;
                pos = row.h.front().begin();
            }
            for (; derivative <= row.h.size();) {
                const auto& h = row.h[derivative-1];
                while (pos != h.end()) {
                    auto& [e,a] = *pos++;
                    if (e[0] + shift[0] >= limit-loss+weights[derivative]) break;
                    const unsigned power = e[derivative]+shift[derivative];
                    if (!power) continue;
                    k = sum(e,shift);
                    k[0] -= weights[derivative];
                    --k[derivative];
                    c = a*power;
                    r = layer-1;
                    return true;
                }
                if (++derivative <= row.h.size()) pos = row.h[derivative-1].begin();
            }
            return false;
        }
    };
    std::vector<Frame> stack;

    // C_r(k) = [u^r] NF(x^k). Entries are shared across columns.
    // A cached result being constructed can never be requested as
    // a child because the preceding order is acyclic.
    const Vector& coefficient(const Key& input, int layer) {
        auto visit = [&](const Key& k, int r, const Q& weight) -> const Vector* {
            const unsigned limit = st.cutoff+r*loss;
            if (k[0] >= limit) return &empty;
            cost.spend(1);
            auto& cache = table[r];
            auto [entry,fresh] = cache.try_emplace(k);
            Vector& result = entry->second;
            if (!fresh) return &result;
            if (cache.size() > 580000) throw Declined{};
            auto b = st.basis.find(k);
            if (b != st.basis.end()) {
                if (!r) result.emplace(b->second,1);
                return &result;
            }
            const auto* row = st.divisor(k);
            if (!row) throw std::logic_error("Missing gradient reduction.");
            stack.emplace_back(*row,difference(k,row->head()),r,limit,&result,weight);
            return nullptr;
        };
        auto accumulate = [&](const Vector& v, const Q& c) {
            if (v.empty()) return;
            cost.charge(c,v.size());
            for (const auto& [j,a] : v) add(*stack.back().result,j,c*a);
        };
        if (const auto* v = visit(input,layer,1)) return *v;
        Key k;
        Q c;
        int r;
        for (;;) {
            if (stack.back().next(k,r,c,loss,st.weights)) {
                if (const auto* v = visit(k,r,c)) accumulate(*v,c);
            } else {
                const auto* v = stack.back().result;
                c = std::move(stack.back().weight);
                stack.pop_back();
                if (stack.empty()) return *v;
                accumulate(*v,c);
            }
        }
    }
public:
    Coefficients(const Staircase& st, const Poly& f, Budget& cost)
        : st(st), f(f), cost(cost), table(max_layers+1), computed(st.basis.size(),-1) {
        for (const auto& row : st.rows) for (size_t i = 0; i < row.h.size(); ++i) {
            if (row.h[i].empty()) continue;
            unsigned d = row.head()[0]+st.weights[i+1];
            unsigned a = row.h[i].begin()->first[0];
            if (d > a) loss = std::max(loss,d-a);
        }
        if (st.sum_weights == st.weights.size()-1)
            loss = std::min(loss,st.cutoff+1);
    }

    // Only extend column j for powers of u that occur in the
    // negative principal parts supported on the jth basis element.
    void extend(Space& A, const Space& W) {
        const int mu = static_cast<int>(st.basis.size());
        std::vector<int> through(mu,1);
        for (const auto& v : W) for (const auto& [k,c] : v) {
            const int layer = (-k+mu-1)/mu;
            if (layer >= static_cast<int>(max_layers)) throw Declined{};
            const int j = k+layer*mu;
            through[j] = std::max(through[j],layer+1);
        }
        const unsigned degree = f.begin()->first[0];
        // Subtract the Euler derivative of f divided by its order.
        // Its normal form on a monomial is a known diagonal u term,
        // so only the higher homogeneous parts need reduction.
        for (const auto& [m,j] : st.basis) while (computed[j] < through[j]) {
            const int r = ++computed[j];
            const int offset = r*mu;
            if (r == 1) add(A[j],offset+j,Q(m[0]+st.sum_weights)/degree);
            for (const auto& [k,c] : f) {
                if (m[0]+k[0] >= st.cutoff+r*loss) break;
                if (k[0] == degree) continue;
                Q a = c;
                a *= static_cast<int>(degree)-k[0];
                a /= degree;
                const auto& v = coefficient(sum(k,m),r);
                cost.charge(a,v.size());
                for (const auto& [i,b] : v) add(A[j],offset+i,a*b);
            }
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
    if (generators.size() > 2000 || columns.size() > 1700) throw Declined{};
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
Space residue(const Space& W, const Space& A, Budget& cost, int& keep) {
    const int mu = static_cast<int>(A.size());
    std::map<int,Vector> pivots;
    for (int i = 0; i < mu; ++i) pivots[i] = {{i,1}};
    for (const auto& v : W) pivots.emplace(v.begin()->first,v);
    for (const auto& v : W) {
        if (!pivots.erase(v.begin()->first+mu))
            throw std::logic_error("Brieskorn saturation failed the lattice inclusion.");
    }
    Space out;
    keep = 0;
    for (const auto& [i,v] : pivots) {
        if (i <= 0) ++keep;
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

// Pass to a complement of the known subspace before the next
// batch of independent images. Earlier generators need not be
// applied again. The new vectors generate the quotient of the
// enlarged subspace by the old one.
void project(Vector& v, const Space& known, Budget& cost) {
    for (const Vector& row : known) {
        auto i = v.find(row.begin()->first);
        if (i == v.end()) continue;
        Q c = -i->second;
        cost.charge(c,row.size());
        for (const auto& [j,a] : row) add(v,j,c*a);
    }
}

size_t enlarge(Space& known, Space& images, Budget& cost) {
    for (auto& v : images) project(v,known,cost);
    images.erase(std::remove_if(images.begin(),images.end(),
        [](const Vector& row) { return row.empty(); }),images.end());
    if (images.empty()) return 0;
    auto extra = span(images,cost);
    for (auto& v : known) project(v,extra,cost);
    const size_t count = extra.size();
    known.insert(known.end(),std::make_move_iterator(extra.begin()),
                 std::make_move_iterator(extra.end()));
    return count;
}

// Pass to the quotient by the stable span of residue classes of
// functions vanishing at the point. Nonconstant standard monomials
// with removed pivots already reduce to later nonconstant monomials
// by the uW relations. The remaining nonconstant representatives
// therefore generate exactly this span under the action.
Space point_residue(Space T, int keep, Budget& cost) {
    const int mu = static_cast<int>(T.size());
    if (keep == mu) return T;
    Space relations, images;
    for (int j = 0; j < mu; ++j) {
        T[j].erase(T[j].lower_bound(keep),T[j].end());
        if (j >= keep && !T[j].empty()) images.push_back(std::move(T[j]));
    }
    T.resize(keep);
    for (;;) {
        const auto first = relations.size();
        if (!enlarge(relations,images,cost)) break;
        images.clear();
        for (size_t j = first; j < relations.size(); ++j) {
            Vector image;
            for (const auto& [i,c] : relations[j]) {
                cost.charge(c,T[i].size());
                for (const auto& [k,a] : T[i]) add(image,k,c*a);
            }
            if (!image.empty()) images.push_back(std::move(image));
        }
    }
    std::vector<int> index(keep);
    for (const auto& v : relations) index[v.begin()->first] = -1;
    int count = 0;
    for (int& i : index) if (i >= 0) i = count++;
    Space out(count);
    for (int j = 0; j < keep; ++j) if (index[j] >= 0) {
        project(T[j],relations,cost);
        for (const auto& [i,c] : T[j]) out[index[j]].emplace(index.at(i),c);
    }
    return out;
}

Space saturate(const Staircase& st, const Poly& f, Budget& cost, bool point_quotient = false) {
    const int mu = static_cast<int>(st.basis.size());
    Space A(mu), W;
    Coefficients columns(st,f,cost);
    size_t first = 0;
    for (;;) {
        columns.extend(A,W);
        Space next;
        auto include = [&](const Vector& v) {
            Vector image = action(A,v,cost);
            image.erase(image.lower_bound(0),image.end());
            if (!image.empty()) next.push_back(std::move(image));
        };
        if (W.empty()) {
            for (int i = 0; i < mu; ++i) include({{i,1}});
        } else {
            for (size_t j = first; j < W.size(); ++j) include(W[j]);
        }
        first = W.size();
        if (!enlarge(W,next,cost)) break;
    }
    int keep;
    Space T = residue(W,A,cost,keep);
    if (point_quotient) return point_residue(std::move(T),keep,cost);
    return T;
}

// The reduced roots are rational in (-n,0). A denominator h is
// the order of an eigenvalue on the integral Milnor cohomology,
// so phi(h) <= mu. For mu <= 65536, h has at most six distinct
// prime divisors (phi(2*3*5*7*11*13*17) = 92160) and h/phi(h) < 6.
// Thus numerator and denominator have size <= 72*mu for n <= 12.
// One prime greater than twice the square of this bound separates all
// roots, provided the entries of the residue are integral at that prime.
struct ModularMatrix {
    nmod_mat_t data;
    ModularMatrix(slong r, slong c, ulong p) { nmod_mat_init(data,r,c,p); }
    ModularMatrix(int size, ulong p) : ModularMatrix(size,size,p) {}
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

// Tarjan components of the action in sink-first order. The diagonal
// blocks give the characteristic polynomial, but off-diagonal entries
// can connect equal eigenvalues into longer Jordan chains.
struct Blocks {
    const Space& columns;
    std::vector<std::vector<int>> members;
    std::vector<int> owner;
    std::vector<std::set<int>> out, in;
    std::vector<int> stack, index, low;
    int seen = 0;

    void visit(int i) {
        index[i] = low[i] = seen++;
        stack.push_back(i);
        for (const auto& [j,c] : columns[i]) {
            if (index[j] < 0) {
                visit(j);
                low[i] = std::min(low[i],low[j]);
            } else if (owner[j] < 0) {
                low[i] = std::min(low[i],index[j]);
            }
        }
        if (low[i] != index[i]) return;
        const int block = static_cast<int>(members.size());
        members.emplace_back();
        do {
            int j = stack.back();
            stack.pop_back();
            owner[j] = block;
            members.back().push_back(j);
        } while (owner[i] < 0);
    }

    explicit Blocks(const Space& columns) : columns(columns), owner(columns.size(),-1),
        index(columns.size(),-1), low(columns.size()) {
        for (int i = 0; i < static_cast<int>(columns.size()); ++i)
            if (index[i] < 0) visit(i);
        out.resize(members.size());
        in.resize(members.size());
        for (size_t i = 0; i < columns.size(); ++i)
            for (const auto& [j,c] : columns[i]) if (owner[i] != owner[j]) {
                out[owner[i]].insert(owner[j]);
                in[owner[j]].insert(owner[i]);
            }
    }

    Space restrict_to(const std::vector<int>& ids) const {
        std::vector<int> compact(columns.size(),-1);
        for (size_t j = 0; j < ids.size(); ++j) compact[ids[j]] = static_cast<int>(j);
        Space part(ids.size());
        for (size_t j = 0; j < ids.size(); ++j)
            for (const auto& [i,c] : columns[ids[j]])
                if (compact[i] >= 0) part[j].emplace(compact[i],c);
        return part;
    }
};

void reduce_mod(ModularMatrix& matrix, const Space& columns, ulong p) {
    for (size_t j = 0; j < columns.size(); ++j) for (const auto& [i,c] : columns[j])
        nmod_mat_entry(matrix.data,i,j) = nmod_div(mpz_fdiv_ui(c.get_num_mpz_t(),p),
            mpz_fdiv_ui(c.get_den_mpz_t(),p),matrix.data->mod);
}

// Only keep components on paths between two blocks containing q,
// allowing paths of length zero. In the block expansion of (s-T)^-1
// any prefix before the first such block and suffix after the last
// have regular inverses at q. They cannot raise the maximum order.
// Conversely every path with endpoints in the retained set stays
// there, so all retained inverse entries are unchanged. Weakly
// disconnected parts contribute by maximum.
int largest_block(const Blocks& graph, const std::map<int,int>& occurrences,
                  const Q& q, ulong a, ulong p) {
    const int count = static_cast<int>(graph.members.size());
    std::vector<bool> from(count), to(count), used(count);
    for (const auto& [i,m] : occurrences) from[i] = to[i] = true;
    for (int i = count-1; i >= 0; --i) if (from[i])
        for (int j : graph.out[i]) from[j] = true;
    for (int i = 0; i < count; ++i) if (to[i])
        for (int j : graph.in[i]) to[j] = true;
    int longest = 1;
    for (const auto& occurrence : occurrences) {
        const int start = occurrence.first;
        if (used[start]) continue;
        std::vector<int> ids, todo{start};
        used[start] = true;
        int multiplicity = 0;
        while (!todo.empty()) {
            int i = todo.back();
            todo.pop_back();
            const auto& members = graph.members[i];
            ids.insert(ids.end(),members.begin(),members.end());
            auto found = occurrences.find(i);
            if (found != occurrences.end()) multiplicity += found->second;
            for (const auto* edges : {&graph.in[i], &graph.out[i]})
                for (int j : *edges) if (from[j] && to[j] && !used[j]) {
                    todo.push_back(j);
                    used[j] = true;
                }
        }
        if (multiplicity <= longest) continue;
        const int n = static_cast<int>(ids.size());
        if (n > 900) throw Declined{};
        auto part = graph.restrict_to(ids);
        ModularMatrix shifted(n,p);
        reduce_mod(shifted,part,p);
        for (int j = 0; j < n; ++j) {
            auto& v = nmod_mat_entry(shifted.data,j,j);
            v = nmod_sub(v,a,shifted.data->mod);
        }
        // Nullity can only increase modulo p. Nullity one proves
        // there is a single block over the rationals.
        const int length = modular::rank(shifted.data) == n-1 ? multiplicity
                          : block_length(part,q,multiplicity);
        longest = std::max(longest,length);
    }
    return longest;
}

RootOrders polynomial(const Space& columns, int mu) {
    static_assert(max_mu <= 65536 && max_variables <= 12);
    Z d = 1;
    for (const auto& v : columns) for (const auto& [i,c] : v) d = lcm(d,c.get_den());
    const auto bound = 2ULL*72*72*mu*mu;
    if (bound > std::numeric_limits<ulong>::max()/2) throw Declined{};
    ulong p = static_cast<ulong>(bound);
    do {
        p = n_nextprime(p,1);
    } while (mpz_divisible_ui_p(d.get_mpz_t(),p));

    Blocks graph(columns);
    std::map<ulong,std::map<int,int>> locations;
    for (size_t i = 0; i < graph.members.size(); ++i) {
        const auto& ids = graph.members[i];
        const int n = static_cast<int>(ids.size());
        if (n > 320) throw Declined{};
        auto part = graph.restrict_to(ids);
        ModularMatrix matrix(n,p);
        reduce_mod(matrix,part,p);
        if (n == 1) {
            locations[nmod_mat_entry(matrix.data,0,0)][i] = 1;
            continue;
        }
        for (const auto& [a,m] : eigenvalues(matrix,n,p)) locations[a][i] = m;
    }
    RootOrders orders;
    for (const auto& [a,occurrences] : locations) {
        auto q = lift(a,p);
        orders.emplace(q,largest_block(graph,occurrences,q,a,p));
    }
    return orders;
}

// Separate exponent classes using diagonal symmetries of the working
// jet. Each step gives an integral linear form divisible by p on the
// support. Record its remainder on a monomial and use the quotient
// for the next step. Monomials whose difference belongs to the support
// lattice always receive identical labels, including after division.
struct Digit {
    size_t axis;
    unsigned prime;
    std::vector<std::pair<size_t,unsigned>> additions;

    unsigned apply(std::vector<uint64_t>& x) const {
        auto& v = x[axis];
        for (auto [i,a] : additions) v += a*x[i];
        unsigned digit = v%prime;
        v /= prime;
        return digit;
    }
};

std::vector<Digit> characters(const Poly& f) {
    std::vector<std::vector<uint64_t>> support;
    for (const auto& [e,c] : f) support.emplace_back(e.begin()+1,e.end());
    const size_t n = support[0].size();
    std::vector<Digit> result;
    // Each of at most twelve rounds increases the maximum exponent
    // by at most n, as a factor. Even before division the bound is
    // 31 * 12^12 * 648 < 2^64. Free columns use only pivot columns.
    static_assert(max_degree <= 648 && max_variables <= 12);
    unsigned rounds = 0;
    for (unsigned p : {2,3,5,7,11,13,17,19,23,29,31}) {
        for (int level = 0; level < 6 && rounds < 12; ++level) {
            ModularMatrix m(support.size(),n,p);
            for (size_t i = 0; i < support.size(); ++i)
                for (size_t j = 0; j < n; ++j) nmod_mat_entry(m.data,i,j) = support[i][j]%p;
            auto pivots = modular::echelon(m.data).pivots;
            for (slong j = 0; j < static_cast<slong>(n); ++j) {
                if (std::find(pivots.begin(),pivots.end(),j) != pivots.end()) continue;
                Digit step{static_cast<size_t>(j),p,{}};
                for (size_t i = 0; i < pivots.size(); ++i) {
                    const unsigned a = nmod_mat_entry(m.data,i,j);
                    if (a) step.additions.emplace_back(pivots[i],p-a);
                }
                for (auto& row : support) if (step.apply(row))
                    throw std::logic_error("Invalid exponent congruence.");
                result.push_back(std::move(step));
            }
            if (pivots.size() == n) break;
            ++rounds;
        }
    }
    return result;
}

RootOrders separated_residues(Staircase& st, const Poly& f, Budget& cost, bool point_quotient) {
    const int mu = static_cast<int>(st.basis.size());
    const auto digits = mu >= 32 ? characters(f) : std::vector<Digit>{};
    std::map<Key,std::map<Key,int>> pieces;
    for (const auto& [e,unused] : st.basis) {
        Key label;
        if (!digits.empty()) {
            std::vector<uint64_t> powers(e.begin()+1,e.end());
            for (const auto& d : digits) {
                auto a = d.apply(powers);
                if (point_quotient && a) break;
                label.push_back(a);
            }
            if (label.size() != digits.size()) continue;
        }
        auto& group = pieces[label];
        if (group.size() >= max_piece) throw Declined{};
        group.emplace(e,static_cast<int>(group.size()));
    }
    RootOrders orders;
    for (auto& [label,group] : pieces) {
        st.basis = std::move(group);
        auto T = saturate(st,f,cost,point_quotient);
        if (T.empty()) continue;
        // The size of one piece need not bound the degree of the
        // cyclotomic polynomial. Use the original length throughout.
        for (const auto& [root,order] : polynomial(T,mu))
            orders[root] = std::max(orders[root],order);
    }
    return orders;
}

std::optional<RootOrders> graded_roots(const Poly& f, const Key& weights, bool point_quotient) {
    try {
        const auto df = gradient(f,weights);
        Staircase st(weights);
        Budget basis_cost{2400000}, series_cost{22000000};
        bool closed = false;
        if (*std::max_element(weights.begin(),weights.end()) == 1) {
            try {
                Budget initial_cost{300000};
                closed = st.homogeneous_staircase(df,initial_cost);
            } catch (const Declined&) {
                // Resume on the full jet when the initial forms do not close.
            }
        }
        for (unsigned cap = 8; cap <= max_cap; cap *= 2) {
            if (closed || st.build(df,cap,basis_cost)) {
                auto orders = separated_residues(st,f,series_cost,point_quotient);
                if (!point_quotient) ++orders[-1];
                return orders;
            }
        }
    } catch (const Declined&) {
        // A work limit may change the grading or the solver only.
    }
    return std::nullopt;
}

} // namespace

std::optional<RootOrders> residue_orders(const ResidueColumns& columns) {
    if (columns.empty() || columns.size() > max_piece) return std::nullopt;
    try {
        return polynomial(columns,static_cast<int>(columns.size()));
    } catch (const Declined&) {
        return std::nullopt;
    }
}

std::optional<RootOrders> isolated_roots(const Terms& input, const Row& point, bool point_quotient) {
    if (point.size() < 2 || point.size() > max_variables || input.size() > 4096) return std::nullopt;
    try {
        auto f = centred_jet(input,point);
        sparsify(f,point.size());
        Key weights(point.size()+1,1);
        weights[0] = 0;
        if (auto result = graded_roots(f,weights,point_quotient)) return result;
        if (auto alternative = balance(f,point.size()))
            return graded_roots(f,*alternative,point_quotient);
    } catch (const Declined&) {
        // The budgets only choose between exact methods.
    }
    return std::nullopt;
}

} // namespace atlas::bernstein
