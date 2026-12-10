#pragma once

// Exact filtered jets for the sparse Global method (native/ae_tm_global.cpp).
// VERBATIM copies of struct Jet, screening_prime, PrimitiveRows and
// check_prefix of native/ae_codimension.cpp (anonymous namespace there), so
// that the Global method can prove the lower bound c_D >= U of the
// A_e-codimension without calling ae_codimension. Keep in step with upstream.
#include "jet_module.hpp"
#include "local_monomial.hpp"

#include <optional>
#include <set>
#include <type_traits>

namespace atlas::local::tmg_jets {
using namespace jet_module;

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

// The first prime above 2^61 that divides no numerator or denominator of
// the components, so the screen reduces the same map with the same support.
inline std::optional<ulong> screening_prime(const Basis& f) {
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
inline bool check_prefix(const Basis& f, Jet<Rational>& jet, size_t goal) {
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


} // namespace atlas::local::tmg_jets
