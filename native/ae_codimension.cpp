#include "ae_codimension.hpp"
#include "ae_graded.hpp"
#include "ae_special.hpp"
#include "local_dimension.hpp"
#include "local_monomial.hpp"
#include "primary_decomposition.hpp"

#include <flint/fmpq.h>
#include <flint/nmod.h>
#include <flint/ulong_extras.h>

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <type_traits>

namespace atlas::local {
namespace {

// A p-vector of source jets in total-degree order, with position m*p+j.
using Index = unsigned;
using Exponent = std::vector<unsigned>;

// An exact rational. FLINT keeps a small numerator and denominator inside
// the words themselves, so the short coefficients of jet rows need neither
// allocation nor multiprecision gcds.
struct Rational {
    fmpq_t v;
    Rational() noexcept { fmpq_init(v); }
    explicit Rational(const mpq_class& q) { fmpq_init(v); fmpq_set_mpq(v, q.get_mpq_t()); }
    Rational(const Rational& other) { fmpq_init(v); fmpq_set(v, other.v); }
    Rational(Rational&& other) noexcept { *v = *other.v; fmpq_init(other.v); }
    Rational& operator=(Rational other) noexcept { fmpq_swap(v, other.v); return *this; }
    ~Rational() { fmpq_clear(v); }
};

// A residue modulo the screening prime of the calling thread. The screen
// repeats the jet closures without coefficient growth; see screened().
thread_local nmod_t screen_modulus;
struct Residue {
    ulong v = 0;
};

// A coefficient denominator vanishes modulo the screening prime.
struct UnluckyPrime {};

// The field operations of the exact and the screening jets.
void assign(Rational& a, const mpq_class& q) { fmpq_set_mpq(a.v, q.get_mpq_t()); }
void assign(Residue& a, const mpq_class& q) {
    const ulong p = screen_modulus.n;
    const ulong den = mpz_fdiv_ui(q.get_den_mpz_t(), p);
    if (den == 0) throw UnluckyPrime{};
    a.v = nmod_mul(mpz_fdiv_ui(q.get_num_mpz_t(), p), n_invmod(den, p), screen_modulus);
}
bool is_zero(const Rational& a) { return fmpq_is_zero(a.v); }
bool is_zero(const Residue& a) { return a.v == 0; }
size_t bits(const Rational& a) { return fmpz_bits(fmpq_numref(a.v)) + fmpz_bits(fmpq_denref(a.v)); }
void set_one(Rational& a) { fmpq_one(a.v); }
void set_one(Residue& a) { a.v = 1; }
void add_to(Rational& r, const Rational& a) { fmpq_add(r.v, r.v, a.v); }
void add_to(Residue& r, const Residue& a) { r.v = nmod_add(r.v, a.v, screen_modulus); }
void set_product(Rational& r, const Rational& a, const Rational& b) { fmpq_mul(r.v, a.v, b.v); }
void set_product(Residue& r, const Residue& a, const Residue& b) { r.v = nmod_mul(a.v, b.v, screen_modulus); }
// r = r - a*b and r = -a*b.
void sub_product(Rational& r, const Rational& a, const Rational& b) { fmpq_submul(r.v, a.v, b.v); }
void sub_product(Residue& r, const Residue& a, const Residue& b) {
    r.v = nmod_sub(r.v, nmod_mul(a.v, b.v, screen_modulus), screen_modulus);
}
void set_negated_product(Rational& r, const Rational& a, const Rational& b) {
    fmpq_mul(r.v, a.v, b.v);
    fmpq_neg(r.v, r.v);
}
void set_negated_product(Residue& r, const Residue& a, const Residue& b) {
    r.v = nmod_neg(nmod_mul(a.v, b.v, screen_modulus), screen_modulus);
}

// The nonzero coefficients of a row in increasing column order.
template <class F>
struct Term {
    Index col;
    F value;
};
template <class F>
using Row = std::vector<Term<F>>;

template <class F>
void sort_columns(Row<F>& row) {
    std::sort(row.begin(), row.end(), [](const Term<F>& a, const Term<F>& b) { return a.col < b.col; });
}

// Add the terms of equal columns and drop zero sums.
template <class F>
Row<F> collect(Row<F> terms) {
    sort_columns(terms);
    Row<F> row;
    row.reserve(terms.size());
    for (auto& term : terms) {
        if (!row.empty() && row.back().col == term.col) {
            add_to(row.back().value, term.value);
            if (is_zero(row.back().value)) row.pop_back();
        } else {
            row.push_back(std::move(term));
        }
    }
    return row;
}

// Divide a row by its leading coefficient.
void make_monic(Row<Rational>& row) {
    const Rational lc = row.front().value;
    if (!fmpq_is_one(lc.v))
        for (auto& term : row) fmpq_div(term.value.v, term.value.v, lc.v);
}
void make_monic(Row<Residue>& row) {
    const ulong inverse = n_invmod(row.front().value.v, screen_modulus.n);
    if (inverse != 1)
        for (auto& term : row) term.value.v = nmod_mul(term.value.v, inverse, screen_modulus);
}
constexpr Index missing = std::numeric_limits<Index>::max();

struct JetLimit {};
struct Budget {
    static constexpr size_t max_columns = 10000;
    size_t steps = 12000000;
    void use(size_t count) {
        if (count > steps) throw JetLimit{};
        steps -= count;
    }
};

class Monomials {
    std::map<Exponent, Index> ids_;
    std::vector<Index> parent_, axis_, next_;
public:
    const Index width, cutoff;
    std::vector<Index> degree;

    Monomials(Index n, Index d, Index components) : width(n), cutoff(d) {
        // Each monomial has one construction by appending variables in sorted order.
        // The binomial count is checked before constructing any exponent vectors.
        size_t count = 1;
        for (Index k = 1; k <= d; ++k) {
            count = count * (static_cast<size_t>(n) + k) / k;
            if (count > Budget::max_columns / components || count > 1000000 / n)
                throw JetLimit{};
        }
        std::vector<Exponent> powers;
        powers.reserve(count);
        powers.emplace_back(n);
        degree.push_back(0);
        parent_.push_back(0);
        axis_.push_back(0);
        for (size_t m = 0; m < powers.size() && degree[m] < d; ++m) {
            for (Index axis = axis_[m]; axis < n; ++axis) {
                powers.push_back(powers[m]);
                ++powers.back()[axis];
                degree.push_back(degree[m] + 1);
                parent_.push_back(m);
                axis_.push_back(axis);
            }
        }
        for (Index m = 0; m < powers.size(); ++m) ids_.emplace(powers[m],m);
        next_.resize((std::lower_bound(degree.begin(),degree.end(),d) - degree.begin()) * n);
        for (Index m = 0; degree[m] < d; ++m) {
            for (Index axis = 0; axis < n; ++axis) {
                ++powers[m][axis];
                next_[m*n+axis] = ids_.at(powers[m]);
                --powers[m][axis];
            }
        }
    }

    Index id(const Powers& powers) const {
        Exponent small;
        small.reserve(width);
        unsigned total = 0;
        for (const auto& exponent : powers) {
            if (exponent > cutoff - total) return missing;
            total += exponent.get_ui();
            small.push_back(exponent.get_ui());
        }
        return ids_.at(small);
    }

    Index shift(Index m, Index axis) const { return next_[m*width+axis]; }

    Index product(Index m, Index b) const {
        // Caller checks the total degree before multiplying.
        while (b) {
            m = shift(m,axis_[b]);
            b = parent_[b];
        }
        return m;
    }
};

// Keep the normalized rows by smallest nonzero column. The derivative space
// below is common to both tangent spaces and stays stable under multiplication.
template <class F>
class Echelon {
    std::vector<Row<F>> rows_;
    const Echelon* base_;
    Budget& budget_;
    Row<F> scratch_;
public:
    std::vector<Index> pivots;
    Echelon(size_t width, Budget& budget, const Echelon* base = nullptr)
        : rows_(width), base_(base), budget_(budget) {}

    const Row<F>& row(Index pivot) const { return rows_[pivot]; }
    bool occupied(Index i) const {
        return !rows_[i].empty() || (base_ && !base_->rows_[i].empty());
    }

    // Remove the coefficient of r[at] at a normalized pivot and keep only
    // the terms after it. Every other basis term follows the pivot column,
    // so a merge keeps the column order. Coordinate rows need no rational
    // multiplication.
    void reduce_pivot(Row<F>& r, size_t at, const Row<F>& basis) {
        scratch_.clear();
        if (basis.size() == 1) {
            for (size_t i = at+1; i < r.size(); ++i) scratch_.push_back(std::move(r[i]));
            r.swap(scratch_);
            return;
        }
        const F lc = std::move(r[at].value);
        budget_.use(basis.size());
        scratch_.reserve(r.size()-at-1+basis.size()-1);
        size_t i = at+1, j = 1;
        while (i < r.size() || j < basis.size()) {
            if (j == basis.size() || (i < r.size() && r[i].col < basis[j].col)) {
                scratch_.push_back(std::move(r[i++]));
                continue;
            }
            if (i < r.size() && r[i].col == basis[j].col) {
                sub_product(r[i].value, lc, basis[j].value);
                if (!is_zero(r[i].value)) scratch_.push_back(std::move(r[i]));
                ++i;
            } else {
                Term<F> term{basis[j].col, F()};
                set_negated_product(term.value, lc, basis[j].value);
                scratch_.push_back(std::move(term));
            }
            ++j;
        }
        r.swap(scratch_);
    }

    // Canonical representatives use only columns outside the Jacobian pivots.
    // They keep target products sparse on nonlinear coordinate changes.
    Row<F> remainder(Row<F> r) {
        Row<F> kept;
        // Terms before i have been kept or dropped. Reduction only adds
        // terms after the pivot column, which are not yet irreducible.
        for (size_t i = 0; i < r.size();) {
            const Row<F>& basis = rows_[r[i].col];
            if (basis.empty()) {
                kept.push_back(std::move(r[i++]));
            } else if (basis.size() == 1) {
                ++i;
            } else {
                reduce_pivot(r,i,basis);
                i = 0;
            }
        }
        return kept;
    }

    // Whether the row was independent of the basis.
    bool insert(Row<F> r) {
        while (!r.empty()) {
            const Index pivot = r.front().col;
            const Row<F>& basis = rows_[pivot].empty() && base_ ? base_->rows_[pivot] : rows_[pivot];
            if (basis.empty()) {
                make_monic(r);
                budget_.use(r.size());
                rows_[pivot] = std::move(r);
                pivots.push_back(pivot);
                return true;
            }
            reduce_pivot(r,0,basis);
        }
        return false;
    }
};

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
        for (auto& row : derivatives) {
            sort_columns(row);
            jacobian.insert(std::move(row));
        }
        source_closure(jacobian);
    }

    // A coefficient can vanish modulo the screening prime.
    static void push(Row<F>& row, Index col, const mpq_class& c) {
        Term<F> term{col, F()};
        assign(term.value,c);
        if (!is_zero(term.value)) row.push_back(std::move(term));
    }

    void source_closure(Echelon<F>& space) {
        for (size_t i = 0; i < space.pivots.size(); ++i) {
            const Row<F>& row = space.row(space.pivots[i]);
            if (mons.degree[row.front().col/p] == mons.cutoff) continue;
            for (Index x = 0; x < mons.width; ++x) {
                Row<F> shifted;
                for (const auto& [col,c] : row) {
                    const Index m = col/p;
                    if (mons.degree[m] == mons.cutoff) break;
                    shifted.push_back({mons.shift(m,x)*p + col%p,c});
                }
                // Multiplication by x is injective on monomials.
                sort_columns(shifted);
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

    // The target span modulo the Jacobian jets is spanned by the products
    // f^b e_k. Extending every independent product by each f_j reaches them
    // all: if f^c e_k depends on rows already present, so do its multiples on
    // their extensions, since df(R^n) is closed under multiplication and
    // truncation. Each product is kept as its normal form modulo the Jacobian
    // jets alone, and f_j times that form has the normal form of the next
    // product. Normal forms are short, and products of them do not compound
    // the coefficient growth of elimination against the other target rows.
    size_t tangent(Index& first_full, size_t& height) {
        Echelon<F> tangent(p*mons.degree.size(),budget,&jacobian);
        struct Product {
            Exponent b;
            Index k;
            Row<F> normal;
        };
        std::vector<Product> independent;
        std::set<std::pair<Exponent,Index>> seen;
        const auto add = [&](Exponent b, Index k, Row<F> row) {
            Row<F> normal = jacobian.remainder(std::move(row));
            if (tangent.insert(normal)) independent.push_back({std::move(b),k,std::move(normal)});
        };
        for (Index k = 0; k < p; ++k) {
            Row<F> unit(1);
            unit[0].col = k;
            set_one(unit[0].value);
            seen.emplace(Exponent(p),k);
            add(Exponent(p),k,std::move(unit));
        }
        for (size_t i = 0; i < independent.size(); ++i) {
            for (Index j = 0; j < p; ++j) {
                Exponent b = independent[i].b;
                ++b[j];
                const Index k = independent[i].k;
                if (!seen.emplace(b,k).second) continue;
                const Row<F>& normal = independent[i].normal;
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
                Row<F> product = collect(std::move(terms));
                if (!product.empty()) add(std::move(b),k,std::move(product));
            }
            independent[i].normal = Row<F>();  // Every extension has been added.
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

std::optional<Screen> screen(const Basis& f, Index n, Index degree, Budget& work) {
    const auto prime = screening_prime(f);
    if (!prime) return std::nullopt;
    nmod_init(&screen_modulus,*prime);
    try {
        Jet<Residue> jet(f,n,degree,work);
        Index d;
        size_t height;
        const size_t count = jet.tangent(d,height);
        return Screen{count,d};
    } catch (const UnluckyPrime&) {
        return std::nullopt;
    }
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

Screened screened(const Basis& f, Index n, Index degree, Index contact, Budget& screen_work) {
    std::optional<Screen> found;
    try {
        found = screen(f,n,degree,screen_work);
    } catch (const JetLimit&) {
        screen_work.steps = 0;
        return {};
    }
    if (!found) return {};
    if (found->full_from + contact > degree + 1) return {std::nullopt, found->full_from};
    size_t count = 0;
    if (found->full_from > 0) {
        // This one exact computation decides the answer. It replaces the
        // exact jets at D, so it has its own allowance of twice their work.
        Budget exact;
        exact.steps *= 2;
        Jet<Rational> below(f,n,found->full_from-1,exact);
        Index d;
        size_t height;
        count = below.tangent(d,height);
    }
    if (count != found->count) return {};
    auto result = answer(true,count,"extended_tangent_jets");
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
    bool other_methods_tried = false;
    size_t lower_bound = 0;
    Index last_degree = 0;
    const auto alternate = [&]() -> std::optional<Json::Value> {
        other_methods_tried = true;
        if (auto graded = ae_graded(f,names,contact)) return graded;
        if (!contact && positive_contact_dimension(f,names))
            return answer(false,0,"positive_dimensional_contact_support");
        return std::nullopt;
    };

    Index checkpoint = 1;
    unsigned probes_left = 0;
    // Exact elimination costs no more than a residue screen while the target
    // coefficients fit in half a machine word. Once they outgrow it, the
    // screen chooses the jet degrees, and exact work happens below the tail.
    bool screening = false;
    for (Index degree = 1;;) {
        const bool at_checkpoint = degree == checkpoint;
        Index d = degree + 1;
        bool exact = true;
        try {
            Budget& work = at_checkpoint ? budget : probe_budget;
            std::optional<Jet<Rational>> jet;
            if (!contact) {
                jet.emplace(f,names.size(),degree,work);
                const Index k = jet->contact_order();
                if (k <= degree) contact = k;
            }
            if (screening && contact) {
                auto outcome = screened(f,names.size(),degree,*contact,screen_budget);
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

        // A screen grows steeply with the degree. Go to the first degree at
        // which a full tail can certify, or else step up by a quarter.
        if (screening) {
            checkpoint = degree = contact && d <= degree ? d + *contact - 1
                                                         : degree + std::max<Index>(1, degree/4);
            continue;
        }
        // For wide graphs a doubled jet can be much larger than the first
        // possible certificate at d+k-1. Probe that cutoff, and allow one
        // refinement if a full tail appears. Keep the doubling checkpoints
        // so a gap in a later layer cannot send the next trial past them.
        if (at_checkpoint) {
            checkpoint *= 2;
            probes_left = 2;
        }
        const bool wide_graph = names.size() + 2*f.size() >= 10;
        if (wide_graph && contact && degree >= 8 && probes_left && probe_budget.steps &&
            (at_checkpoint || d <= degree)) {
            degree = std::min(checkpoint, d + *contact - 1);
            --probes_left;
        } else {
            degree = checkpoint;
        }
    }
    if (!other_methods_tried)
        if (auto result = alternate()) return *result;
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
