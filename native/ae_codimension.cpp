#include "ae_codimension.hpp"
#include "ae_graded.hpp"
#include "ae_filtered_surface.hpp"
#include "ae_line.hpp"
#include "jet_module.hpp"
#include "ae_special.hpp"
#include "local_dimension.hpp"
#include "local_monomial.hpp"
#include "primary_decomposition.hpp"

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <type_traits>

namespace atlas::local {
using namespace jet_module;
namespace {

// The jets of the source Jacobian module and of the target span at one
// degree, over Q or modulo the screening prime.
template <class F>
struct Jet {
    const Index p;
    Monomials mons;
    Budget& budget;
    Echelon<F> jacobian;
    std::vector<Row<F>> images;

    Jet(const Basis& f, Index n, Index degree, Budget& work)
        : p(f.size()), mons(n,degree,p), budget(work),
          jacobian(mons.degree.size()*p,work), images(p) {
        std::vector<Row<F>> derivatives(n);
        for (Index j = 0; j < p; ++j) {
            for (const auto& [powers,c] : f[j]) {
                const auto order = total_degree(powers);
                if (order > degree + 1) continue;
                if (order <= degree) push(images[j],mons.id(powers),c);
                Powers lowered = powers;
                for (Index i = 0; i < n; ++i) if (powers[i] > 0) {
                    --lowered[i];
                    push(derivatives[i],mons.id(lowered)*p+j,c*powers[i]);
                    ++lowered[i];
                }
            }
        }
        // Distinct exponents give distinct columns in each row.
        for (auto& row : images) sort_columns(row);
        for (auto& row : derivatives) sort_columns(row);
        const size_t allowance = budget.steps;
        try {
            jacobian.standard_basis(derivatives,mons,p);
        } catch (const JetLimit&) {
            // Pair growth cannot consume the original closure's budget.
            jacobian.reset();
            budget.steps = allowance;
            for (auto& row : derivatives) jacobian.insert(std::move(row));
            source_closure(jacobian);
        }
    }

    // A coefficient can vanish modulo the screening prime.
    static void push(Row<F>& row, Index col, const mpq_class& c) {
        Term<F> term{col, F()};
        assign(term.value,c);
        if (!is_zero(term.value)) row.push_back(std::move(term));
    }

    void source_closure(Echelon<F>& space, size_t start = 0) {
        for (size_t i = start; i < space.pivots.size(); ++i) {
            const Row<F>& row = space.row(space.pivots[i]);
            if (mons.degree[row.front().col/p] == mons.cutoff) continue;
            for (Index x = 0; x < mons.width; ++x) {
                Row<F> shifted;
                for (const auto& [col,c] : row) {
                    const Index m = col/p;
                    if (mons.degree[m] == mons.cutoff) break;
                    shifted.push_back({mons.shift(m,x)*p + col%p,c});
                }
                // The graded monomial order is invariant under translation.
                space.insert(std::move(shifted));
            }
        }
    }

    Index first_full_power(const Echelon<F>& space) const {
        // All columns of degrees >= k are pivots, hence their span belongs
        // to this jet subspace by descending triangular substitution.
        for (Index i = p*mons.degree.size(); i > 0; --i) {
            if (!space.occupied(i-1)) return mons.degree[(i-1)/p]+1;
        }
        return 0;
    }

    Index contact_order() {
        Echelon<F> contact(p*mons.degree.size(),budget,&jacobian);
        for (const Row<F>& f : images) for (Index j = 0; j < p; ++j) {
            Row<F> row;
            for (const auto& [m,c] : f) row.push_back({m*p+j,c});
            contact.insert(std::move(row));
        }
        source_closure(contact);
        return first_full_power(contact);
    }

    Row<F> multiply(const Row<F>& normal, Index j) {
        if (normal.empty()) return {};
        Row<F> terms;
        for (const auto& [a,coeff] : images[j]) {
            if (mons.degree[a]+mons.degree[normal.front().col/p] > mons.cutoff) break;
            for (const auto& [col,c] : normal) {
                if (mons.degree[a]+mons.degree[col/p] > mons.cutoff) break;
                budget.use(1);
                terms.push_back({mons.product(col/p,a)*p+col%p,F()});
                set_product(terms.back().value,c,coeff);
            }
        }
        return collect(std::move(terms));
    }

    // Add (f)^t M before taking the target span. The new generators
    // require SOURCE closure. A dependence modulo the target alone would
    // not justify dropping any of these multiples.
    void target_power(Index t) {
        const auto start = jacobian.pivots.size();
        auto extend = [&](auto&& self, const Row<F>& row, Index first, Index left) -> void {
            for (Index j = first; j < p; ++j) {
                budget.use(1);
                auto next = jacobian.remainder(multiply(row,j));
                if (next.empty()) continue;
                if (left == 1) jacobian.insert(std::move(next));
                else self(self,next,j,left-1);
            }
        };
        for (Index j = 0; j < p; ++j) {
            Row<F> unit(1);
            unit.front().col = j;
            set_one(unit.front().value);
            extend(extend,unit,0,t);
        }
        source_closure(jacobian,start);
    }

    struct Shift {
        Index degree = 0;
        std::vector<Row<F>> rows;
    };

    // The target span modulo the Jacobian jets is spanned by the products
    // f^b e_k. Extending every independent product by each f_j reaches them
    // all: if f^c e_k depends on rows already present, so do its multiples on
    // their extensions, since df(R^n) is closed under multiplication and
    // truncation. Each product is kept as its normal form modulo the Jacobian
    // jets alone, and f_j times that form has the normal form of the next
    // product. Normal forms are short, and products of them do not compound
    // the coefficient growth of elimination against the other target rows.
    size_t tangent(Index& first_full, size_t& height, Shift* cache = nullptr) {
        Echelon<F> tangent(p*mons.degree.size(),budget,&jacobian);
        // Old columns have exactly the same ids in the larger jet.
        // If ord(g^r) = D-D_old then g^r kills the ambiguity of each
        // old representative. The inherited span modulo df is stable
        // under every f_j. Only products with exponent of g < r remain.
        Index axis = missing, exponent = 0;
        if (cache && cache->degree && cache->degree < mons.cutoff) {
            const Index gap = mons.cutoff-cache->degree;
            for (Index j = 0; j < p; ++j) if (!images[j].empty()) {
                const auto order = mons.degree[images[j].front().col];
                if (order && gap % order == 0 &&
                    (axis == missing || images[j].size()*(gap/order) < images[axis].size()*exponent)) {
                    axis = j;
                    exponent = gap/order;
                }
            }
            if (axis != missing) for (auto& row : cache->rows) {
                for (Index k = 0; k < exponent; ++k) row = multiply(row,axis);
                tangent.insert(jacobian.remainder(std::move(row)));
            }
        }
        // A product of target order above the cutoff vanishes before
        // reduction. For small boxes index all possible (b,k) by mixed
        // radix, avoiding both tree lookups and per-product exponent
        // vectors. Larger boxes keep the sparse set.
        std::vector<Index> stride(p), radix(p);
        Index box = p;
        for (Index j = 0; j < p; ++j) {
            stride[j] = box;
            if (images[j].empty()) { radix[j] = 1; continue; }
            radix[j] = 1+mons.cutoff/mons.degree[images[j].front().col];
            if (j == axis) radix[j] = std::min(radix[j],exponent);
            if (box > 262144/radix[j]) { box = 0; break; }
            box *= radix[j];
        }
        struct Product {
            Exponent b;
            Index key;
            Row<F> normal;
        };
        std::vector<Product> independent;
        std::vector<bool> visited(box);
        std::set<std::pair<Exponent,Index>> seen;
        const auto add = [&](Exponent b, Index key, Row<F> row) {
            Row<F> normal = jacobian.remainder(std::move(row));
            if (tangent.insert(normal)) independent.push_back({std::move(b),key,std::move(normal)});
        };
        for (Index k = 0; k < p; ++k) {
            Row<F> unit(1);
            unit[0].col = k;
            set_one(unit[0].value);
            add(Exponent(box ? 0 : p),k,std::move(unit));
        }
        for (size_t i = 0; i < independent.size(); ++i) {
            for (Index j = 0; j < p; ++j) {
                if (images[j].empty()) continue;
                Index key = independent[i].key;
                Exponent b;
                if (box) {
                    if (key/stride[j]%radix[j]+1 == radix[j]) continue;
                    key += stride[j];
                    if (visited[key]) continue;
                    visited[key] = true;
                } else {
                    b = independent[i].b;
                    ++b[j];
                    if (j == axis && b[j] >= exponent) continue;
                    if (!seen.emplace(b,key).second) continue;
                }
                Row<F> product = multiply(independent[i].normal,j);
                if (!product.empty()) add(std::move(b),key,std::move(product));
            }
            independent[i].normal = Row<F>();
        }
        if (cache) {
            *cache = {};
            size_t terms = 0;
            for (Index pivot : tangent.pivots) terms += tangent.row(pivot).size();
            if (terms <= 250000) {
                cache->degree = mons.cutoff;
                for (Index pivot : tangent.pivots) cache->rows.push_back(tangent.row(pivot));
            }
        }
        first_full = first_full_power(tangent);
        height = 0;
        if constexpr (std::is_same_v<F,Rational>)
            for (const Index pivot : tangent.pivots)
                for (const auto& term : tangent.row(pivot)) height = std::max(height, bits(term.value));
        return p*mons.degree.size() - jacobian.pivots.size() - tangent.pivots.size();
    }
};

Polynomial determinant(const std::vector<Basis>& rows, size_t i,
                       const std::vector<size_t>& columns) {
    if (columns.size() == 1) return rows[i][columns[0]];
    Polynomial result;
    for (size_t j = 0; j < columns.size(); ++j) {
        const auto& entry = rows[i][columns[j]];
        if (entry.empty()) continue;
        auto sub = columns;
        sub.erase(sub.begin()+j);
        auto minor = determinant(rows,i+1,sub);
        auto term = primary::multiply(entry,minor);
        for (const auto& [e,c] : term) {
            auto& coefficient = result[e];
            if (j%2) coefficient -= c; else coefficient += c;
            if (!coefficient) result.erase(e);
        }
    }
    return result;
}

// The contact cokernel has support V(f, I_p(df)). A positive-dimensional
// support proves infinite extended codimension: modulo (f), target vector
// fields have only their p constant values. Avoid computing large minors in
// this optional test; the general jet certificate remains available.
bool positive_contact_dimension(const Basis& f, const std::vector<std::string>& names) {
    const size_t n = names.size(), p = f.size();
    if (n > 6 || (p <= n && p > 3)) return false;
    for (const auto& g : f)
        if (g.size() > 12 || max_total_degree(g) > 24) return false;
    Basis ideal = f;
    if (p <= n) {
        std::vector<Basis> jac(p,Basis(n));
        for (size_t i = 0; i < p; ++i) for (const auto& [e,c] : f[i]) {
            Powers derivative = e;
            for (size_t j = 0; j < n; ++j) if (e[j] != 0) {
                --derivative[j];
                jac[i][j].emplace(derivative,c*e[j]);
                ++derivative[j];
            }
        }
        std::vector<size_t> cols(p);
        for (size_t j=0;j<p;++j) cols[j]=j;
        while (true) {
            auto minor = determinant(jac,0,cols);
            if (!minor.empty()) ideal.push_back(std::move(minor));
            size_t j=p;
            while (j && cols[j-1] == n-p+j-1) --j;
            if (!j) break;
            ++cols[j-1];
            for (size_t h=j;h<p;++h) cols[h]=cols[h-1]+1;
        }
    }
    return dimension_at_point(ideal,names,std::vector<mpq_class>(n),false,false).dimension > 0;
}

Json::Value answer(bool finite, size_t value, const char* method) {
    Json::Value result(Json::objectValue);
    result["finite"] = finite;
    result["value"] = finite ? Json::Value(std::to_string(value)) : Json::Value();
    result["method"] = method;
    return result;
}

// The jet count and the first full tangent layer modulo a prime.
struct Screen {
    size_t count;
    Index full_from;
};

// The first prime above 2^61 that divides no numerator or denominator of
// the components, so the screen reduces the same map with the same support.
std::optional<ulong> screening_prime(const Basis& f) {
    ulong prime = UWORD(1) << 61;
    for (int tries = 0; tries < 16; ++tries) {
        prime = n_nextprime(prime,1);
        bool divides = false;
        for (const auto& component : f)
            for (const auto& [powers,c] : component)
                divides = divides || mpz_divisible_ui_p(c.get_num_mpz_t(),prime)
                                  || mpz_divisible_ui_p(c.get_den_mpz_t(),prime);
        if (!divides) return prime;
    }
    return std::nullopt;
}

} // namespace

// If m^k M is contained in (f) M, then m^(kt) M is contained in
// (f)^t M. The jet through kt-1 therefore computes N/(y)^t N exactly.
// A matching modular upper bound at t+1 kills (y)^t N by Nakayama.
std::optional<Json::Value> ae_target_adic(const Basis& f, Index n, Index k, Index t) {
    const auto prime = screening_prime(f);
    if (!prime || !k || !t || t > 48 || k > Budget::max_columns/(t+1)) return std::nullopt;
    try {
        Budget work;
        work.steps /= 4;
        nmod_init(&screen_modulus,*prime);
        Index d;
        size_t height;
        const Index degree = k*(t+1)-1;
        Jet<Residue> upper(f,n,degree,work);
        upper.target_power(t+1);
        const auto bound = upper.tangent(d,height);
        Jet<Rational> lower(f,n,k*t-1,work);
        lower.target_power(t);
        if (lower.tangent(d,height) != bound) return std::nullopt;
        auto out = answer(true,bound,"extended_tangent_jets");
        out["contact_order"] = k;
        out["jet_degree"] = degree;
        return out;
    } catch (const JetLimit&) {
        return std::nullopt;
    } catch (const UnluckyPrime&) {
        return std::nullopt;
    }
}

namespace {

std::optional<Screen> screen(const Basis& f, Index n, Index degree, Budget& work, Jet<Residue>::Shift& cache) {
    const auto prime = screening_prime(f);
    if (!prime) return std::nullopt;
    nmod_init(&screen_modulus,*prime);
    try {
        Jet<Residue> jet(f,n,degree,work);
        Index d;
        size_t height;
        const auto left = work.steps;
        size_t count;
        try {
            count = jet.tangent(d,height,&cache);
        } catch (const JetLimit&) {
            if (!cache.degree) throw;
            cache = {};
            work.steps = left;
            count = jet.tangent(d,height);
        }
        return Screen{count,d};
    } catch (const UnluckyPrime&) {
        return std::nullopt;
    }
}

// Run only on a screen's last exact prefix. We need an
// upper bound on rank, so stop as soon as the unprocessed rows cannot
// possibly raise it beyond the modular rank.
struct PrimitiveRows {
    using IntegerRow = Row<mpz_class>;
    std::vector<IntegerRow> basis;
    IntegerRow current, next;
    size_t rank = 0;
    Budget& budget;
    size_t bytes = 32000000;

    static size_t storage(const mpz_class& x) {
        const auto size = mpz_sizeinbase(x.get_mpz_t(),2);
        if (size > 65536) throw JetLimit{};
        return sizeof(Term<mpz_class>) + (size+7)/8;
    }

    PrimitiveRows(size_t columns, Budget& work) : basis(columns), budget(work) {}

    void insert(const Row<Rational>& row) {
        mpz_class a, b, d = 1, x;
        for (const auto& t : row) {
            fmpz_get_mpz(a.get_mpz_t(), fmpq_denref(t.value.v));
            d = lcm(d, a);
            storage(d);
        }
        current.clear();
        for (const auto& t : row) {
            fmpz_get_mpz(a.get_mpz_t(), fmpq_denref(t.value.v));
            fmpz_get_mpz(b.get_mpz_t(), fmpq_numref(t.value.v));
            current.push_back({t.col, (d/a)*b});
            storage(current.back().value);
        }
        while (!current.empty()) {
            auto& q = basis[current.front().col];
            if (q.empty()) {
                for (const auto& t : current) {
                    const auto cost = storage(t.value);
                    if (cost > bytes) throw JetLimit{};
                    bytes -= cost;
                }
                q.swap(current);
                ++rank;
                return;
            }
            budget.use(q.size() + current.size());
            if (q.size() == 1) {
                current.erase(current.begin());
                continue;
            }
            // Cross-multiply by the coprime parts of the two pivots.
            d = gcd(current.front().value, q.front().value);
            a = q.front().value / d;
            b = current.front().value / d;
            next.clear();
            size_t i = 1, j = 1;
            d = 0;
            while (i < current.size() || j < q.size()) {
                const auto col = std::min(i < current.size() ? current[i].col : missing,
                                          j < q.size() ? q[j].col : missing);
                if (i < current.size() && current[i].col == col) x = a*current[i++].value;
                else x = 0;
                if (j < q.size() && q[j].col == col)
                    mpz_submul(x.get_mpz_t(), b.get_mpz_t(), q[j++].value.get_mpz_t());
                if (x != 0) {
                    storage(x);
                    if (d != 1) d = gcd(x,d);
                    next.push_back({col, std::move(x)});
                }
            }
            if (d != 1)
                for (auto& t : next)
                    mpz_divexact(t.value.get_mpz_t(), t.value.get_mpz_t(), d.get_mpz_t());
            current.swap(next);
        }
    }
};

// Check the modular corank against a complete list of rational target
// products. High-order rows tend to supply many dependencies early.
bool check_prefix(const Basis& f, Jet<Rational>& jet, size_t goal) {
    const auto& mons = jet.mons;
    const auto p = jet.p;
    const size_t columns = p*mons.degree.size();
    const auto available = columns - jet.jacobian.pivots.size();
    if (goal > available) return false;
    const size_t target_rank = available - goal;
    struct Product {
        Index first, omit;
        Row<Rational> normal;
    };
    // Bound the complete list before materializing any rows. Include
    // a copy of the whole monomial set for the Euler defect.
    constexpr size_t row_limit = 50000;
    const auto limit = row_limit/(p+1);
    std::vector<size_t> counts(mons.cutoff+1);
    counts[0] = 1;
    size_t count = 1;
    for (const auto& image : jet.images) if (!image.empty()) {
        const auto order = mons.degree[image.front().col];
        for (Index d = order; d <= mons.cutoff; ++d) {
            count += counts[d-order];
            if (count > limit) throw JetLimit{};
            counts[d] += counts[d-order];
        }
    }
    std::vector<Product> pending;
    size_t bytes = 32000000;
    size_t terms_left = 1000000;
    auto append = [&](Index first, Index omit, Row<Rational> row) {
        auto normal = jet.jacobian.remainder(std::move(row));
        if (normal.empty()) return;
        if (normal.size() > terms_left || pending.size() >= row_limit) throw JetLimit{};
        terms_left -= normal.size();
        for (const auto& term : normal) {
            const auto size = bits(term.value);
            const auto cost = sizeof(term)+(size+7)/8;
            if (size > 65536 || cost > bytes) throw JetLimit{};
            bytes -= cost;
        }
        pending.push_back({first,omit,std::move(normal)});
    };
    Index omit = missing;
    Row<Rational> defect;
    // Modulo df, E(f) - diag(d)f equals -diag(d)f. Replace multiples
    // of f_s e_s by its defect and unrestricted rows in the other slots.
    Index largest = 0;
    for (Index j = 0; j < p; ++j) {
        if (jet.images[j].empty()) continue;
        const auto d = mons.degree[jet.images[j].front().col];
        if (d > largest) { largest = d; omit = j; }
        for (const auto& [e,c] : f[j]) {
            const auto m = mons.id(e);
            if (m != missing && mons.degree[m] > d)
                jet.push(defect, m*p+j, c*(mons.degree[m]-d));
        }
    }
    sort_columns(defect);
    if (!defect.empty()) append(0, missing, std::move(defect));
    for (Index j = 0; j < p; ++j) {
        Row<Rational> unit(1);
        unit[0].col = j;
        set_one(unit[0].value);
        append(0, j == omit ? omit : missing, std::move(unit));
    }
    // One sorted path per monomial. Only a zero Jacobian remainder
    // prunes this tree. The online fallback instead extends independent rows.
    for (size_t i = 0; i < pending.size(); ++i) {
        const Index skip = pending[i].omit;
        for (Index j = pending[i].first; j < p; ++j) {
            if (j == skip) continue;
            auto terms = jet.multiply(pending[i].normal,j);
            if (!terms.empty()) append(j, skip, std::move(terms));
        }
    }
    std::sort(pending.begin(), pending.end(), [&](const Product& a, const Product& b) {
        const auto da = mons.degree[a.normal.front().col/p];
        const auto db = mons.degree[b.normal.front().col/p];
        if (da != db) return da > db;
        return a.normal.size() < b.normal.size();
    });
    PrimitiveRows rows(columns, jet.budget);
    size_t left = pending.size();
    for (const auto& product : pending) {
        if (rows.rank + left <= target_rank) return true;
        rows.insert(product.normal);
        if (rows.rank > target_rank) return false;
        --left;
    }
    return rows.rank <= target_rank;
}

// Certify the tangent jets at degree D through a screen modulo p.
//
// Let A be the matrix of generator rows x^a df and f^b e_k at degree D, and
// suppose the screen finds every column of degree >= d among the pivots.
// Truncating below degree d leaves A', the generators at degree d-1. Ranks
// cannot grow modulo p, and the d-tail E lies in the row space modulo p, so
//     rank_Q A >= rank_p A = rank_p A' + dim E.
// If the exact count at degree d-1 equals the screen count, rank_Q A' equals
// rank_p A'. Since rank_Q A <= rank_Q A' + dim E, the rational row space then
// contains E too, and its count at degree D is the exact count at degree d-1.
// Rational echelon forms grow most near the full tail, which this avoids.
// An unlucky prime only lowers ranks. When the counts differ, the exact jets
// at D decide. A prime that hides a full tail can delay or prevent a
// certificate, but never changes a reported value.
struct Screened {
    std::optional<Json::Value> result;  // a certified codimension
    std::optional<Index> full_from;     // the first full layer modulo p, short of a certificate
};

Screened screened(const Basis& f, Index n, Index degree, Index contact, Budget& screen_work,
                  size_t previous_count, Index previous_full, Jet<Residue>::Shift& cache) {
    std::optional<Screen> found;
    try {
        found = screen(f,n,degree,screen_work,cache);
    } catch (const JetLimit&) {
        screen_work.steps = 0;
        return {};
    }
    if (!found) return {};
    // If the last exact prefix already attained this count before the
    // final k layers, monotonicity and the modular upper bound suffice.
    const bool reuse = previous_count == found->count && previous_full <= degree + 1 - contact;
    if (!reuse && found->full_from + contact > degree + 1)
        return {std::nullopt, found->full_from};
    if (!reuse && found->full_from > 0) {
        // This one exact computation decides the answer. It replaces the
        // exact jets at D, so it has its own allowance of twice their work.
        Budget exact;
        exact.steps *= 2;
        Jet<Rational> below(f,n,found->full_from-1,exact);
        const auto allowance = exact.steps;
        bool proved = false;
        try {
            proved = check_prefix(f,below,found->count);
        } catch (const JetLimit&) {
            // Exhaustion gives no inequality. The Jacobian is unchanged.
        }
        if (!proved) {
            exact.steps = allowance;
            Index d;
            size_t height;
            if (below.tangent(d,height) != found->count) return {};
        }
    }
    auto result = answer(true,found->count,"extended_tangent_jets");
    result["jet_degree"] = degree;
    result["contact_order"] = contact;
    return {result, std::nullopt};
}

} // namespace

Json::Value ae_codimension(const Basis& f, const std::vector<std::string>& names) {
    if (f.empty() || names.empty())
        throw std::invalid_argument("Provide at least one source coordinate and one map component.");
    const Powers origin(names.size());
    for (const auto& component : f)
        if (component.count(origin)) throw std::invalid_argument("Each map component must vanish at the origin.");
    if (auto special = ae_special(f,names)) return *special;

    Budget budget, probe_budget, screen_budget;
    probe_budget.steps /= 2;
    // A residue step takes constant time, about 0.1 microseconds, unlike an
    // exact step on growing rationals. This allows some 15 seconds of screens.
    screen_budget.steps *= 16;
    std::optional<Index> contact;
    Jet<Residue>::Shift cache;
    bool other_methods_tried = false;
    bool deferred_graph = false;
    bool tried_lines = false;
    size_t lower_bound = 0;
    Index last_degree = 0, previous_full = missing;
    const auto alternate = [&]() -> std::optional<Json::Value> {
        other_methods_tried = true;
        // On wide maps a contact proof at the next checkpoint can
        // replace graph elimination by bounded weighted ranks.
        deferred_graph = !contact && names.size() > 2 && names.size()+2*f.size() > 8;
        if (!deferred_graph)
            if (auto graded = ae_graded(f,names,contact)) return graded;
        if (f.size() > names.size() && ae_line_obstruction(f,names.size(),false))
            return answer(false,0,"restricted_tangent_module");
        if (!contact && positive_contact_dimension(f,names))
            return answer(false,0,"positive_dimensional_contact_support");
        return std::nullopt;
    };

    Index checkpoint = 1;
    if (names.size() == 1) {
        // The image ideal in Q[[t]] is (t^m), m the smallest order.
        // Through degree m-1 the target contributes only constants and
        // the derivative fills at most one slot of the last layer. With
        // p>1 the first possible certificate therefore has D >= 2m-1.
        // Skip redundant small checkpoints, retaining the usual powers
        // of two and the original search when m is too large.
        mpz_class order = 0;
        for (const auto& g : f) if (!g.empty()) {
            const auto& e = g.begin()->first.front();
            if (!order || e < order) order = e;
        }
        if (order > 1 && order <= 32 && 2*order*f.size() <= 512) {
            contact = order.get_ui();
            while (2*checkpoint < 2*(*contact)) checkpoint *= 2;
        }
    }
    unsigned probes_left = 0;
    // Exact elimination costs no more than a residue screen while the target
    // coefficients fit in half a machine word. Once they outgrow it, the
    // screen chooses the jet degrees, and exact work happens below the tail.
    bool screening = false;
    for (Index degree = checkpoint;;) {
        const bool at_checkpoint = degree == checkpoint;
        Index d = degree + 1;
        bool exact = true;
        try {
            Budget& work = at_checkpoint ? budget : probe_budget;
            std::optional<Jet<Rational>> jet;
            if (!contact) {
                jet.emplace(f,names.size(),degree,work);
                const Index k = jet->contact_order();
                if (k <= degree) {
                    contact = k;
                    if (other_methods_tried) {
                        if (auto result = ae_graded(f,names,contact,!deferred_graph)) return *result;
                        deferred_graph = false;
                    }
                }
            }
            if (screening && contact) {
                auto outcome = screened(f,names.size(),degree,*contact,screen_budget,
                                        lower_bound,previous_full,cache);
                if (outcome.result) return *outcome.result;
                // Exact jets of this size would not finish either.
                if (!screen_budget.steps) break;
                if (outcome.full_from) {
                    d = *outcome.full_from;
                    exact = false;
                }
            }
            if (exact) {
                if (!jet) jet.emplace(f,names.size(),degree,work);
                size_t height;
                lower_bound = jet->tangent(d,height);
                last_degree = degree;
                previous_full = d;
                screening = screening || height > 32;
            }
        } catch (const JetLimit&) {
            if (at_checkpoint) break;
            // A failed optional probe cannot spend the ordinary checkpoints'
            // work allowance. Disable further probes and resume that sequence.
            probe_budget.steps = 0;
            degree = checkpoint;
            continue;
        }
        // Write M = R^p/df R^n and N = M/(f*B)^p, B = QQ[[y]].
        // Nakayama on m^k M proves m^k M ⊂ (f) M from the contact jets.
        // M is then finite over B by completeness. The k full A layers imply
        // image(m^d M in N) = image(m^(d+k) M in N) ⊂ (y) image(m^d M).
        // Nakayama over B kills this image, proving the exact colength.
        if (exact && contact && d + *contact <= degree + 1) {
            auto result = answer(true,lower_bound,"extended_tangent_jets");
            result["jet_degree"] = degree;
            result["contact_order"] = *contact;
            return result;
        }
        if (degree >= 4 && !other_methods_tried)
            if (auto result = alternate()) return *result;

        if (!tried_lines && degree >= 16 && f.size() > names.size()) {
            tried_lines = true;
            if (ae_line_obstruction(f,names.size(),true))
                return answer(false,0,"restricted_tangent_module");
        }

        // A screen grows steeply with the degree. Go to the first degree at
        // which a full tail can certify, or else step up by a quarter.
        if (screening) {
            checkpoint = degree = contact && d <= degree ? d + *contact - 1
                                                         : degree + std::max<Index>(1, degree/4);
            continue;
        }
        // A doubled jet can be much larger than the first possible
        // certificate at d+k-1. Once an exact full layer appears, probe
        // that cutoff on smaller graphs too if it saves a quarter of the
        // degree. Keep the independent doubling checkpoints in case a
        // later layer has a gap.
        if (at_checkpoint) {
            checkpoint *= 2;
            probes_left = 2;
        }
        const bool wide_graph = names.size() + 2*f.size() >= 10;
        const bool shorter = contact && d <= degree && 4*(d+*contact-1) <= 3*checkpoint;
        if ((wide_graph || shorter) && contact && degree >= 8 && probes_left && probe_budget.steps &&
            (at_checkpoint || d <= degree)) {
            degree = std::min(checkpoint, d + *contact - 1);
            --probes_left;
        } else {
            degree = checkpoint;
        }
    }
    if (!other_methods_tried)
        if (auto result = alternate()) return *result;
    if (deferred_graph)
        if (auto result = ae_graded(f,names,contact)) return *result;
    if (f.size() <= names.size() && (ae_line_obstruction(f,names.size(),false) ||
                                     ae_line_obstruction(f,names.size(),true)))
        return answer(false,0,"restricted_tangent_module");
    if (contact && *contact) {
        const Index t = std::max<Index>(1,(last_degree+1)/(*contact));
        if (auto result = ae_target_adic(f,names.size(),*contact,t)) return *result;
    }
    if (names.size() == 2 && f.size() == 3)
        if (auto result = ae_filtered_surface(f)) return *result;
    if (auto result = ae_quadratic(f,names.size())) return *result;
    Json::Value result(Json::objectValue);
    result["finite"] = Json::nullValue;
    result["value"] = Json::nullValue;
    result["method"] = "extended_tangent_jets";
    result["reason"] = "The exact jet work limit was reached before a finite or infinite codimension was certified.";
    result["lower_bound"] = Json::UInt64(lower_bound);
    result["jet_degree"] = last_degree;
    return result;
}
}
