#include "ae_weighted_ranks.hpp"
#include "ae_weighted_quotient.hpp"
#include "ae_projection.hpp"
#include "device_matrix.hpp"
#include "device_rational.hpp"
#include "small_prime_rank.hpp"
#include <flint/fmpz.h>
#include <flint/fmpq.h>
#include <flint/nmod.h>
#include <flint/fmpz_mpoly.h>
#include <flint/ulong_extras.h>
#include <flint/fmpz_mat.h>
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <memory>

namespace atlas::local {
namespace {

// These bounds limit an optional direct calculation. Unfinished ranks must
// be handed to the general solver, including zero pieces without a tail proof.
constexpr int degree_limit = 96;
constexpr size_t matrix_limit = 180000;
constexpr size_t coefficient_bits = 4096;
constexpr size_t monomial_limit = 12000;
constexpr ulong prime = 65521;
using WorkLimit = WeightedRankLimit;

// Positive weights and the degree bound ensure each exponent fits in a byte.
// Within those bounds, multiplying two monomials is carry-free packed addition.
// The componentwise divisibility check also needs the high bit free.
static_assert(degree_limit < 128);
using Packed = std::uint64_t;
using IntegerPolynomial = std::unordered_map<Packed,mpz_class>;
Packed variable(int axis) { return Packed{1} << (8*axis); }
Packed pack(const Powers& powers) {
    Packed m = 0;
    for (size_t i = 0; i < powers.size(); ++i) m += powers[i].get_ui()*variable(i);
    return m;
}

// Appending a variable no smaller than the last gives each monomial one parent.
struct Monomials {
    struct Term { Packed powers; int last; };
    const std::vector<int>& weights;
    std::vector<std::vector<Term>> layers;
    std::unordered_map<Packed,int> column;
    size_t count = 1;

    explicit Monomials(const std::vector<int>& w) : weights(w) {
        const Packed one = 0;
        layers.push_back({{one,0}});
        column.emplace(one,0);
    }

    const std::vector<Term>& layer(int degree) {
        static const std::vector<Term> empty;
        if (degree < 0) return empty;
        if (degree > degree_limit) throw WorkLimit{};
        for (int d = layers.size(); d <= degree; ++d) {
            auto& terms = layers.emplace_back();
            for (int i = 0; i < static_cast<int>(weights.size()); ++i) {
                if (weights[i] > d) continue;
                for (const auto& parent : layers[d-weights[i]]) if (parent.last <= i) {
                    if (++count > monomial_limit) throw WorkLimit{};
                    const auto powers = parent.powers + variable(i);
                    column.emplace(powers,terms.size());
                    terms.push_back({powers,i});
                }
            }
        }
        return layers[degree];
    }
};

struct Table {
    nmod_mat_t residues;
    fmpz_mat_t exact;
    Table(int rows, int cols) {
        nmod_mat_init(residues,rows,cols,prime);
        fmpz_mat_init(exact,rows,cols);
    }
    ~Table() {
        nmod_mat_clear(residues);
        fmpz_mat_clear(exact);
    }
    void set(int row, int col, const mpz_class& value) {
        fmpz_set_mpz(fmpz_mat_entry(exact,row,col),value.get_mpz_t());
        nmod_mat_entry(residues,row,col) = mpz_fdiv_ui(value.get_mpz_t(),prime);
    }
    int corank(int rows, int cols) {
        const slong lower = (modular::offered(residues) ? modular::rank(residues) : modular_rank_in_place<prime>(residues));
        if (lower == std::min(rows,cols)) return cols-lower;
        return cols-rational::rank(exact);
    }
};

struct WeightedRanks {
    std::vector<int> weights, degrees;
    std::vector<IntegerPolynomial> map;
    struct Derivative { int component; Packed shift; mpz_class coefficient; };
    std::vector<std::vector<Derivative>> jacobian;
    Monomials source, target;
    std::unordered_map<Packed,IntegerPolynomial> images;
    size_t remaining_cells = 1200000;
    size_t remaining_products;

    WeightedRanks(const Basis& input, std::vector<int> w, std::vector<int> d, bool compressed)
        : weights(std::move(w)), degrees(std::move(d)), map(input.size()),
          jacobian(weights.size()), source(weights), target(degrees),
          remaining_products(compressed ? 240000 : 80000) {
        // Nonzero independent target scalings preserve the extended tangent
        // quotient. Clear denominators so every rank row is integral.
        for (size_t j = 0; j < map.size(); ++j) {
            const auto& component = input[j];
            mpz_class den = 1, content = 0;
            for (const auto& [e,c] : component) {
                if (mpz_sizeinbase(c.get_den_mpz_t(),2) > coefficient_bits ||
                    mpz_sizeinbase(c.get_num_mpz_t(),2) > coefficient_bits) throw WorkLimit{};
                den = lcm(den,c.get_den());
                if (content != 1) content = gcd(content,c.get_num());
                if (mpz_sizeinbase(den.get_mpz_t(),2) > coefficient_bits) throw WorkLimit{};
            }
            if (!content) throw WorkLimit{};
            // The common numerator factor divides every cleared coefficient.
            // Remove it before taking powers or reducing at a screening prime.
            for (const auto& [e,c] : component) {
                mpz_class coefficient = c.get_num() * (den / c.get_den());
                if (content != 1) mpz_divexact(coefficient.get_mpz_t(),coefficient.get_mpz_t(),content.get_mpz_t());
                if (mpz_sizeinbase(coefficient.get_mpz_t(),2) > coefficient_bits) throw WorkLimit{};
                const Packed monomial = pack(e);
                map[j].emplace(monomial,coefficient);
                for (size_t i = 0; i < e.size(); ++i) {
                    if (e[i]) jacobian[i].push_back({static_cast<int>(j), monomial - variable(i),
                                                     coefficient * e[i]});
                }
            }
        }
        images.emplace(0,IntegerPolynomial{{0,1}});
    }

    // Exceptional weights may ask for images skipped by the projection.
    const IntegerPolynomial& image(const Monomials::Term& monomial) {
        if (const auto it = images.find(monomial.powers); it != images.end()) return it->second;
        const auto parent = monomial.powers - variable(monomial.last);
        auto last = monomial.last;
        while (last && !(parent & (255*variable(last)))) --last;
        const auto& previous = image({parent,last});
        const auto& factor = map[monomial.last];
        if (previous.size() > remaining_products/factor.size()) throw WorkLimit{};
        remaining_products -= previous.size()*factor.size();
        IntegerPolynomial product;
        for (const auto& [e,c] : previous) for (const auto& [f,d] : factor)
            mpz_addmul(product[e+f].get_mpz_t(),c.get_mpz_t(),d.get_mpz_t());
        for (auto it = product.begin(); it != product.end();) {
            if (it->second == 0) {
                it = product.erase(it);
            } else {
                if (mpz_sizeinbase(it->second.get_mpz_t(),2) > coefficient_bits) throw WorkLimit{};
                ++it;
            }
        }
        return images.emplace(monomial.powers,std::move(product)).first->second;
    }

    // Count the original rows, with precisely the Euler family removed.
    // These dimensions bound the rational rank even when specialization
    // enlarged an inherited quotient.
    int lower_bound(int weight) {
        int result = target.layer(weight).size();
        for (int d : degrees) {
            result += static_cast<int>(source.layer(weight+d).size());
            result -= static_cast<int>(target.layer(weight+d).size());
        }
        for (int w : weights) result -= static_cast<int>(source.layer(weight+w).size());
        return std::max(0,result);
    }

    // Test integer functionals against the original Jacobian and target
    // generators, independently of all projected pivots and basis changes.
    bool annihilates(int weight, int count, const std::vector<mpz_class>& dual) {
        std::vector<int> offset;
        int n = 0;
        for (int d : degrees) {
            offset.push_back(n);
            n += source.layer(weight+d).size();
        }
        std::vector<mpz_class> sums(count);
        size_t left = 4000000;
        auto add = [&](int j, Packed m, const mpz_class& c) {
            if (left < static_cast<size_t>(count)) throw WorkLimit{};
            left -= count;
            int base = (offset[j]+source.column.at(m))*count;
            for (int i = 0; i < count; ++i)
                mpz_addmul(sums[i].get_mpz_t(),dual[base+i].get_mpz_t(),c.get_mpz_t());
        };
        auto zero = [&] {
            return std::all_of(sums.begin(),sums.end(),[](const auto& x){ return x == 0; });
        };
        for (size_t i = 0; i < weights.size(); ++i)
            for (const auto& m : source.layer(weight+weights[i])) {
                for (const auto& d : jacobian[i]) add(d.component,d.shift+m.powers,d.coefficient);
                if (!zero()) return false;
            }
        for (size_t j = 0; j < map.size(); ++j)
            for (const auto& m : target.layer(weight+degrees[j])) {
                for (const auto& [e,c] : image(m)) add(j,e,c);
                if (!zero()) return false;
            }
        return true;
    }

    int piece(int weight) {
        int cols = 0, rows = 0;
        std::vector<int> offset;
        for (int degree : degrees) {
            offset.push_back(cols);
            cols += source.layer(weight+degree).size();
            rows += target.layer(weight+degree).size();
        }
        for (int w : weights) rows += source.layer(weight+w).size();
        // Euler's source vector maps to (d_j f_j)_j. Multiplying by each
        // target monomial of weight q expresses its multiple of f_0 e_0 in
        // terms of Jacobian rows and the other target components (d_0 > 0).
        const int euler_rows = target.layer(weight).size();
        rows -= euler_rows;
        if (!cols || (!rows && !euler_rows)) return cols;
        const auto cells = static_cast<size_t>(rows)*cols;
        if (cells > matrix_limit || cells > remaining_cells) throw WorkLimit{};
        remaining_cells -= cells;
        Table matrix(rows,cols);
        int row = 0;
        // Each degree-w tangent relation is either x^a times a column of
        // df (|a|_w = w+weight(x_i)), or a pulled back target monomial.
        for (size_t i = 0; i < weights.size(); ++i) {
            for (const auto& m : source.layer(weight+weights[i])) {
                for (const auto& derivative : jacobian[i])
                    matrix.set(row,offset[derivative.component]+source.column.at(derivative.shift+m.powers),
                               derivative.coefficient);
                ++row;
            }
        }
        for (size_t j = 0; j < map.size(); ++j) {
            for (const auto& m : target.layer(weight+degrees[j])) {
                const auto& pullback = image(m);
                if (j == 0 && (m.powers & 0xff)) continue;
                for (const auto& [e,c] : pullback)
                    matrix.set(row,offset[j]+source.column.at(e),c);
                ++row;
            }
        }
        return matrix.corank(rows,cols);
    }
};

// Fix g = f_s / lc(f_s). The columns in a weight residue are g^r x^a
// with LT(g) not dividing x^a. At fixed weight r is implicit, so the
// label x^a stays unchanged under multiplication by g.
struct ProjectedRanks {
    WeightedRanks& ranks;
    size_t target_axis, euler_axis;
    Packed generator = 0;
    std::vector<std::pair<int,unsigned>> powers;
    size_t cells = 1200000, updates = 12000000;
    ulong modulus;
    nmod_t field{};
    std::vector<std::pair<Packed,ulong>> tail;
    using Expansion = std::unordered_map<Packed,ulong>;
    std::unordered_map<Packed,Expansion> expansions;
    struct Residue {
        WeightedQuotient quotient;
        std::vector<std::unordered_map<Packed,int>> ids;
        int columns = 0;
        Residue(size_t p, size_t& cells, size_t& updates, ulong prime)
            : quotient(cells,updates,prime), ids(p) {}
    };
    std::vector<std::unique_ptr<Residue>> residues;

    ProjectedRanks(WeightedRanks& data, size_t axis, ulong p = 0)
        : ranks(data), target_axis(axis), euler_axis(axis == 0 ? 1 : 0),
          modulus(p), residues(data.degrees[axis]) {
        const auto& g = data.map[axis];
        for (const auto& term : g) generator = std::max(generator,term.first);
        if (p) {
            nmod_init(&field,p);
            const auto lc = mpz_fdiv_ui(g.at(generator).get_mpz_t(),p);
            if (!lc) throw WorkLimit{};
            const auto neg = nmod_neg(n_invmod(lc,p),field);
            for (const auto& [m,c] : g) if (m != generator)
                tail.emplace_back(m,nmod_mul(neg,mpz_fdiv_ui(c.get_mpz_t(),p),field));
        } else if (g.size() != 1) throw WorkLimit{};
        for (size_t i = 0; i < ranks.weights.size(); ++i) {
            const unsigned e = (generator >> (8*i)) & 255;
            if (e) powers.emplace_back(8*i,e);
        }
    }

    Packed representative(Packed m) const {
        unsigned multiplicity = degree_limit;
        for (const auto& [shift,power] : powers)
            multiplicity = std::min(multiplicity,static_cast<unsigned>((m >> shift) & 255)/power);
        return m-multiplicity*generator;
    }

    // x^m = g x^(m-LT) - tail(g) x^(m-LT). All recursive arguments
    // decrease in packed lex order. No division in the normal module.
    const Expansion& expand(Packed m, unsigned depth = 0) {
        if (depth > 256) throw WorkLimit{};
        if (auto it = expansions.find(m); it != expansions.end()) return it->second;
        Expansion values;
        if (representative(m) == m) values.emplace(m,1);
        else {
            values = expand(m-generator,depth+1);
            for (const auto& [a,c] : tail)
                for (const auto& [b,v] : expand(m-generator+a,depth+1)) {
                    if (!updates) throw WorkLimit{};
                    --updates;
                    values[b] = nmod_add(values[b],nmod_mul(c,v,field),field);
                }
        }
        if (values.size() > cells) throw WorkLimit{};
        cells -= values.size();
        return expansions.emplace(m,std::move(values)).first->second;
    }

    template<class Emit>
    void coordinates(Residue& state, int j, Packed m, Emit emit) {
        if (tail.empty()) emit(state.ids[j].at(representative(m)),1);
        else for (const auto& [a,c] : expand(m)) if (c) emit(state.ids[j].at(a),c);
    }

    // Return the independent dual vectors evaluated on ORIGINAL monomials.
    std::vector<ulong> dual(int weight, int count) {
        const int h = residues.size();
        auto& state = *residues[(weight%h+h)%h];
        std::vector<ulong> out(static_cast<size_t>(state.columns)*count);
        size_t index = 0;
        for (size_t j = 0; j < ranks.map.size(); ++j)
            for (const auto& m : ranks.source.layer(weight+ranks.degrees[j])) {
                coordinates(state,j,m.powers,[&](int column, ulong factor) {
                    if (static_cast<size_t>(count) > updates) throw WorkLimit{};
                    updates -= count;
                    for (int k = 0; k < count; ++k)
                        out[index+k] = nmod_add(out[index+k],
                            nmod_mul(factor,state.quotient.residue(column,k),field),field);
                });
                index += count;
            }
        // Canonicalize the basis before CRT. A dual composed over many
        // weights can have much larger height than its reduced basis.
        nmod_mat_t rows;
        nmod_mat_init(rows,count,state.columns,modulus);
        for (int j = 0; j < state.columns; ++j) for (int i = 0; i < count; ++i)
            nmod_mat_entry(rows,i,j) = out[j*count+i];
        const auto rank = modular::echelon(rows).rank;
        for (int j = 0; j < state.columns; ++j) for (int i = 0; i < count; ++i)
            out[j*count+i] = nmod_mat_entry(rows,i,j);
        nmod_mat_clear(rows);
        if (rank != count) throw WorkLimit{};
        return out;
    }

    int piece(int weight) {
        const int period = residues.size();
        auto& state = residues[(weight % period + period) % period];
        if (!state) state = std::make_unique<Residue>(ranks.map.size(),cells,updates,modulus);
        int rows = 0;
        const auto target_boundary = [&](size_t j, Packed m) {
            return !(m & (255*variable(target_axis))) &&
                (j != euler_axis || !(m & (255*variable(j))));
        };
        for (size_t j = 0; j < ranks.map.size(); ++j) {
            const int d = weight+ranks.degrees[j];
            for (const auto& m : ranks.source.layer(d)) if (representative(m.powers) == m.powers) {
                state->ids[j].emplace(m.powers,state->columns++);
            }
            for (const auto& m : ranks.target.layer(d))
                if (target_boundary(j,m.powers)) ++rows;
        }
        for (int w : ranks.weights)
            for (const auto& m : ranks.source.layer(weight+w))
                if (representative(m.powers) == m.powers) ++rows;

        state->quotient.begin(rows,state->columns);
        int row = 0;
        const auto add = [&](int j, Packed m, const mpz_class& c) {
            coordinates(*state,j,m,[&](int column, ulong factor) {
                if (factor == 1) state->quotient.add(row,column,c);
                else state->quotient.add(row,column,c*factor);
            });
        };
        for (size_t i = 0; i < ranks.weights.size(); ++i)
            for (const auto& m : ranks.source.layer(weight+ranks.weights[i])) {
                if (representative(m.powers) != m.powers) continue;
                for (const auto& d : ranks.jacobian[i])
                    add(d.component,d.shift+m.powers,d.coefficient);
                ++row;
            }
        for (size_t j = 0; j < ranks.map.size(); ++j)
            for (const auto& m : ranks.target.layer(weight+ranks.degrees[j])) {
                if (m.powers & (255*variable(target_axis))) continue;
                // Cache the parent even when Euler's identity eliminates its row.
                const auto& image = ranks.image(m);
                if (!target_boundary(j,m.powers)) continue;
                for (const auto& [e,c] : image)
                    add(j,e,c);
                ++row;
            }
        return state->quotient.finish();
    }
};

// For a (n+1)-by-n Jacobian of grade two, Hilbert--Burch identifies
// coker(df) with the ideal of signed maximal minors. The scalar images
// below use that identification only in homogeneous pieces.
struct SignedMinors {
    WeightedRanks& r;
    int shift = 0;
    std::vector<IntegerPolynomial> minors;
    size_t products = 1500000;

    void accumulate(IntegerPolynomial& out, const IntegerPolynomial& a,
                    const IntegerPolynomial& b, bool subtract = false) {
        if (b.empty()) return;
        if (a.size() > products/b.size()) throw WorkLimit{};
        products -= a.size()*b.size();
        for (const auto& [x,c] : a) for (const auto& [y,d] : b) {
            auto& v = out[x+y];
            if (subtract) mpz_submul(v.get_mpz_t(),c.get_mpz_t(),d.get_mpz_t());
            else mpz_addmul(v.get_mpz_t(),c.get_mpz_t(),d.get_mpz_t());
            if (mpz_sizeinbase(v.get_mpz_t(),2) > coefficient_bits) throw WorkLimit{};
        }
    }

    explicit SignedMinors(WeightedRanks& ranks) : r(ranks) {
        const size_t n = r.weights.size(), p = r.map.size();
        if (n+1 != p || n > 5) throw WorkLimit{};
        for (int d : r.degrees) shift += d;
        if (shift > degree_limit) throw WorkLimit{};
        for (int w : r.weights) shift -= w;
        // Exterior products of successive columns, indexed by row subsets.
        std::vector<IntegerPolynomial> wedge(1U<<p);
        wedge[0].emplace(0,1);
        for (size_t i = 0; i < n; ++i) {
            std::vector<IntegerPolynomial> column(p);
            for (const auto& d : r.jacobian[i]) column[d.component][d.shift] = d.coefficient;
            for (unsigned mask = 0; mask < wedge.size(); ++mask) {
                if (static_cast<size_t>(__builtin_popcount(mask)) != i) continue;
                for (size_t j = 0; j < p; ++j) if (!(mask & (1U<<j)))
                    accumulate(wedge[mask | (1U<<j)],wedge[mask],column[j],
                               __builtin_parity(mask>>(j+1)));
            }
        }
        // The gcd must be a nonzero constant and all minors must vanish
        // at zero. The height bound on maximal minors then gives grade two.
        fmpz_mpoly_ctx_t ctx;
        fmpz_mpoly_ctx_init(ctx,n,ORD_LEX);
        fmpz_mpoly_t g, f;
        fmpz_mpoly_init(g,ctx);
        fmpz_mpoly_init(f,ctx);
        bool valid = true;
        for (size_t j = 0; j < p && valid; ++j) {
            auto& minor = wedge[(wedge.size()-1)^(1U<<j)];
            fmpz_mpoly_zero(f,ctx);
            for (auto& [m,c] : minor) if (c != 0) {
                if (!m) valid = false;
                if (j%2) c = -c;
                ulong e[sizeof(Packed)]{};
                for (size_t i = 0; i < n; ++i) e[i] = (m>>(8*i)) & 255;
                fmpz_t z;
                fmpz_init_set_readonly(z,c.get_mpz_t());
                fmpz_mpoly_set_coeff_fmpz_ui(f,z,e,ctx);
                fmpz_clear_readonly(z);
            }
            valid = valid && fmpz_mpoly_gcd(g,g,f,ctx);
            minors.push_back(std::move(minor));
        }
        valid = valid && !fmpz_mpoly_is_zero(g,ctx) && fmpz_mpoly_is_fmpz(g,ctx);
        fmpz_mpoly_clear(g,ctx);
        fmpz_mpoly_clear(f,ctx);
        fmpz_mpoly_ctx_clear(ctx);
        if (!valid) throw WorkLimit{};
    }
};

// The integral dual also works when the scalar screen or sparse
// reductions exceed their own budgets.
struct ScalarRanks : SignedMinors {
    using SignedMinors::SignedMinors;
    // Work in the entire scalar ring, where multiplication by a monomial
    // shift has the same boundary as before. Subtract dim(R/J) only at
    // the requested weights. Intermediate scalar duals may be larger
    // than N but require neither vector columns nor Jacobian rows.
    struct State {
        WeightedQuotient quotient;
        std::unordered_map<Packed,int> ids;
        int next;
        State(size_t& cells, size_t& updates, int start)
            : quotient(cells,updates), next(start) {}
    };
    std::vector<std::unique_ptr<State>> states;
    size_t cells = 1200000, updates = 12000000;

    int piece(int w, const ProjectedRanks& projected) {
        const auto axis = projected.target_axis;
        if (r.map[axis].size() != 1) throw WorkLimit{};
        const int h = r.degrees[axis];
        states.resize(h);
        auto& state = states[(w%h+h)%h];
        if (!state) {
            const int start = -std::max(shift,*std::max_element(r.degrees.begin(),r.degrees.end()));
            state = std::make_unique<State>(cells,updates,start+(w-start)%h);
        }
        int corank = 0;
        for (; state->next <= w; state->next += h) {
            const int q = state->next;
            for (const auto& m : r.source.layer(q+shift))
                if (projected.representative(m.powers) == m.powers)
                    state->ids.emplace(m.powers,state->ids.size());
            std::vector<std::pair<size_t,Monomials::Term>> rows;
            for (size_t j = 0; j < r.map.size(); ++j)
                for (const auto& m : r.target.layer(q+r.degrees[j])) {
                    if (m.powers & (255*variable(axis))) continue;
                    if (j == projected.euler_axis && (m.powers & (255*variable(j)))) continue;
                    rows.emplace_back(j,m);
                }
            state->quotient.begin(rows.size(),state->ids.size());
            int row = 0;
            for (const auto& [j,m] : rows) {
                IntegerPolynomial image;
                accumulate(image,r.image(m),minors[j]);
                for (const auto& [a,c] : image) if (c != 0)
                    state->quotient.add(row,state->ids.at(projected.representative(a)),c);
                ++row;
            }
            corank = state->quotient.finish();
        }
        int dim = 0;
        for (int d : r.degrees) dim += r.source.layer(w+d).size();
        for (int a : r.weights) dim -= r.source.layer(w+a).size();
        return dim-static_cast<int>(state->ids.size())+corank;
    }

};

// Work over the scalar image of the target throughout the sweep. The
// screen gives an upper bound on the normal dimension. When that fails
// to prove equality, replay the outstanding products over the integers.
struct ScalarStaircase : SignedMinors {
    const ProjectedRanks& projected;
    size_t euler;
    // Multiplication by a monomial component g embeds the scalar image
    // at q-h into that at q. Stripping the largest power of g gives the
    // same column labels at both weights. Old leading terms remain valid
    // even if multiplication on the quotient has a kernel.
    using Row = std::vector<std::pair<int,mpz_class>>;
    struct Generator {
        size_t component;
        Packed exponent;
        Row terms;
    };
    std::vector<std::vector<Packed>> dependencies;
    struct State {
        WeightedQuotient screen;
        std::unordered_map<Packed,int> ids;
        std::vector<Generator> pending;
        std::vector<Row> pivots;
        int rank = 0;
        State(size_t& cells, size_t& updates) : screen(cells,updates,prime) {}
    };
    size_t cells = 1200000, updates = 12000000, reductions = 24000000;
    std::vector<std::unique_ptr<State>> states;

    ScalarStaircase(WeightedRanks& data, const ProjectedRanks& projection)
        : SignedMinors(data), projected(projection), euler(projection.euler_axis),
          dependencies(r.map.size()), states(r.degrees[projection.target_axis]) {
        for (size_t j = 0; j < r.map.size(); ++j)
            if (j != projected.target_axis && r.degrees[j] > r.degrees[euler]) euler = j;
    }

    // Divide by the common content only at a new head or after substantial
    // growth. All nonzero scalings preserve the span over QQ.
    static void primitive(std::vector<mpz_class>& v, int end) {
        mpz_class divisor = 0;
        for (int j = end-1; j >= 0 && divisor != 1; --j)
            if (v[j]) mpz_gcd(divisor.get_mpz_t(),divisor.get_mpz_t(),v[j].get_mpz_t());
        if (!divisor) return;
        if (v[end-1] < 0) divisor = -divisor;
        if (divisor != 1) for (int j = 0; j < end; ++j) if (v[j])
            mpz_divexact(v[j].get_mpz_t(),v[j].get_mpz_t(),divisor.get_mpz_t());
    }

    // Integer polynomial reduction, newest columns first. Each sparse
    // reducer is primitive and never needs to be changed by later rows.
    // The accumulator can fill in, so store its coefficients contiguously.
    bool insert(State& state, std::vector<mpz_class>& v) {
        for (int i = static_cast<int>(v.size())-1; i >= 0; --i) {
            if (!v[i]) continue;
            auto& pivot = state.pivots[i];
            const size_t cost = i+1+pivot.size();
            if (cost > reductions) throw WorkLimit{};
            reductions -= cost;
            if (pivot.empty()) {
                primitive(v,i+1);
                for (int j = i; j >= 0; --j) if (v[j]) {
                    if (!cells || mpz_sizeinbase(v[j].get_mpz_t(),2) > coefficient_bits) throw WorkLimit{};
                    --cells;
                    pivot.emplace_back(j,std::move(v[j]));
                }
                ++state.rank;
                return true;
            }
            mpz_class multiplier = std::move(v[i]);
            const auto& leading = pivot.front().second;
            if (leading != 1) {
                const mpz_class common = gcd(leading,multiplier);
                if (common != 1) mpz_divexact(multiplier.get_mpz_t(),multiplier.get_mpz_t(),common.get_mpz_t());
                if (common != leading) {
                    const mpz_class scale = leading/common;
                    for (int j = 0; j < i; ++j) if (v[j]) {
                        v[j] *= scale;
                        if (mpz_size(v[j].get_mpz_t()) > 2*coefficient_bits/GMP_NUMB_BITS) throw WorkLimit{};
                    }
                }
            }
            for (size_t j = 1; j < pivot.size(); ++j) {
                const auto& [column,c] = pivot[j];
                mpz_submul(v[column].get_mpz_t(),multiplier.get_mpz_t(),c.get_mpz_t());
                if (mpz_size(v[column].get_mpz_t()) > 2*coefficient_bits/GMP_NUMB_BITS) throw WorkLimit{};
            }
            if (i && mpz_sizeinbase(multiplier.get_mpz_t(),2) > 1024) primitive(v,i);
        }
        return false;
    }

    // A dependent target term is the leading term of a syzygy. Every
    // multiple in the same slot can be skipped, even in a different
    // weight residue. Exponents are <= 96, so the first underflow always
    // sets a high bit in this packed componentwise divisibility test.
    bool redundant(const Generator& row) const {
        for (Packed m : dependencies[row.component])
            if (!((row.exponent-m) & 0x8080808080808080ULL)) return true;
        return false;
    }

    int piece(int q) {
        const auto axis = projected.target_axis;
        const int h = r.degrees[axis];
        auto& slot = states[(q%h+h)%h];
        if (!slot) slot = std::make_unique<State>(cells,updates);
        State& state = *slot;
        for (const auto& m : r.source.layer(q+shift))
            if (projected.representative(m.powers) == m.powers)
                state.ids.emplace(m.powers,state.ids.size());
        const int width = state.ids.size();
        const size_t begin = state.pending.size();
        for (size_t j = 0; j < r.map.size(); ++j)
            for (const auto& m : r.target.layer(q+r.degrees[j])) {
                if (m.powers & (255*variable(axis))) continue;
                if (j == euler && (m.powers & (255*variable(j)))) continue;
                IntegerPolynomial image;
                accumulate(image,r.image(m),minors[j]);
                state.pending.push_back({j,m.powers,{}});
                auto& row = state.pending.back().terms;
                for (auto& [a,c] : image) if (c != 0)
                    row.emplace_back(state.ids.at(projected.representative(a)),std::move(c));
            }
        // A translation-invariant order in each weight: more powers of g
        // come first (the inherited boundaries), then fewer of the Euler
        // variable, then position and packed exponent. Euler replaces every
        // omitted term by earlier terms, even after target multiplication.
        std::sort(state.pending.begin()+begin,state.pending.end(),[&](const Generator& a, const Generator& b) {
            const Packed mask = 255*variable(euler);
            if ((a.exponent & mask) != (b.exponent & mask)) return (a.exponent & mask) < (b.exponent & mask);
            if (a.component != b.component) return a.component < b.component;
            return a.exponent < b.exponent;
        });
        // The signed-minor identification was proved over QQ. Reduction
        // of these integral products only needs to bound their rank. No
        // assumption on the grade of the specialized minors is needed.
        state.screen.begin(state.pending.size()-begin,width);
        for (size_t i = begin; i < state.pending.size(); ++i)
            for (const auto& [column,c] : state.pending[i].terms) state.screen.add(i-begin,column,c);
        const int rank = width-state.screen.finish();
        int dim = 0;
        for (int d : r.degrees) dim += r.source.layer(q+d).size();
        for (int a : r.weights) dim -= r.source.layer(q+a).size();
        if (dim-rank == r.lower_bound(q)) return dim-rank;

        // Only an unresolved piece needs integer reductions. Earlier
        // boundaries embed into the current space with zero padding.
        state.pivots.resize(width);
        for (auto& row : state.pending) {
            if (redundant(row)) continue;
            if (static_cast<size_t>(width) > reductions) throw WorkLimit{};
            reductions -= width;
            std::vector<mpz_class> v(width);
            for (auto& [column,c] : row.terms) v[column] = std::move(c);
            if (!insert(state,v)) dependencies[row.component].push_back(row.exponent);
        }
        state.pending.clear();
        return dim-state.rank;
    }
};

// Only ranks strictly below the uncompressed row/column bound need a
// reverse inequality. Lift their duals with CRT. Incompatible choices of
// free columns can delay or defeat reconstruction, never certify a rank.
struct Lift {
    int weight, count;
    mpz_class modulus = 1;
    std::vector<mpz_class> entries;

    bool verify(WeightedRanks& ranks, const std::vector<ulong>& values, ulong p) {
        if (entries.empty()) entries.resize(values.size());
        const auto inverse = n_invmod(mpz_fdiv_ui(modulus.get_mpz_t(),p),p);
        nmod_t field;
        nmod_init(&field,p);
        for (size_t i = 0; i < values.size(); ++i) {
            const auto old = mpz_fdiv_ui(entries[i].get_mpz_t(),p);
            entries[i] += modulus*nmod_mul(nmod_sub(values[i],old,field),inverse,field);
        }
        modulus *= p;
        fmpz_t m, x;
        fmpq_t r;
        fmpz_init_set_readonly(m,modulus.get_mpz_t());
        fmpq_init(r);
        std::vector<mpz_class> num(entries.size()), den(entries.size()), scale(count,1);
        bool ok = true;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (!entries[i]) continue;
            fmpz_init_set_readonly(x,entries[i].get_mpz_t());
            ok = fmpq_reconstruct_fmpz(r,x,m);
            fmpz_clear_readonly(x);
            if (!ok) break;
            fmpz_get_mpz(num[i].get_mpz_t(),fmpq_numref(r));
            fmpz_get_mpz(den[i].get_mpz_t(),fmpq_denref(r));
            auto& d = scale[i%count];
            d = lcm(d,den[i]);
            if (mpz_sizeinbase(d.get_mpz_t(),2) > coefficient_bits) { ok = false; break; }
        }
        fmpq_clear(r);
        fmpz_clear_readonly(m);
        if (!ok) return false;
        // The integer columns reduce to nonzero scalings of the last
        // modular basis, hence are independent over Q.
        for (const auto& d : scale) if (mpz_divisible_ui_p(d.get_mpz_t(),p)) return false;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (den[i]) num[i] *= scale[i%count]/den[i];
            if (mpz_fdiv_ui(num[i].get_mpz_t(),p) !=
                nmod_mul(values[i],mpz_fdiv_ui(scale[i%count].get_mpz_t(),p),field)) return false;
        }
        return ranks.annihilates(weight,count,num);
    }
};

// Let I be generated by the components of ordinary order at most k.
// In M/IM, the contact inclusion gives m^k M = m^(k+1) M, hence zero
// by Nakayama. Above the generator bound only degrees of I are needed
// to propagate a zero tail. Report the end of the full certified window,
// including any pieces proved zero by this induction.
struct Tail {
    int largest, bound, needed = 1;

    std::optional<int> end(int weight, int zeros) const {
        if (weight < bound || zeros < needed) return std::nullopt;
        return weight+std::max(0,largest-zeros);
    }
};

std::optional<std::pair<int,int>> selective(WeightedRanks& ranks, size_t axis, const Tail& tail) {
    const int largest = tail.largest;
    const bool surface = ranks.weights.size() == 2 && ranks.degrees.size() == 3;
    std::vector<Lift> pending;
    std::optional<ScalarRanks> scalar;
    bool try_scalar = true;
    int dimension = 0, last = 0;
    ulong p = UWORD(1)<<60;
    int stop = degree_limit-largest;
    if (surface) {
        // A search limit only. Missing this window leaves the exact
        // polynomial charts or graph elimination available to the caller.
        const auto& d = ranks.degrees;
        const auto& a = ranks.weights;
        stop = std::min(stop,d[0]*d[1]*d[2]/(a[0]*a[1])+largest);
    }
    for (int attempt = 0; attempt < 3; ++attempt) {
        p = n_nextprime(p,1);
        ProjectedRanks projected(ranks,axis,p);
        int zeros = 0;
        for (int w = -largest; w <= stop; ++w) {
            const int part = projected.piece(w);
            if (attempt == 0) {
                dimension += part;
                if (!surface && part > ranks.lower_bound(w)) {
                    bool resolved = false;
                    if (try_scalar) try {
                        if (!scalar) scalar.emplace(ranks);
                        const int exact = scalar->piece(w,projected);
                        dimension += exact-part;
                        resolved = true;
                    } catch (const WorkLimit&) {
                        try_scalar = false;
                    }
                    if (!resolved) pending.push_back({w,part,1,{}});
                }
                zeros = part ? 0 : zeros+1;
            }
            auto it = std::find_if(pending.begin(),pending.end(),[&](const auto& a){return a.weight == w;});
            if (it != pending.end() && it->count == part && it->verify(ranks,projected.dual(w,part),p))
                pending.erase(it);
            if (const auto end = tail.end(w,zeros); attempt == 0 && end) {
                last = *end;
                if (surface) {
                    const auto length = finite_surface_length(
                        Powers(ranks.weights.begin(),ranks.weights.end()),
                        Powers(ranks.degrees.begin(),ranks.degrees.end()));
                    if (!length || !length->fits_sint_p()) return std::nullopt;
                    dimension = length->get_si();
                }
                break;
            }
            if (attempt && (pending.empty() || w >= pending.back().weight)) break;
            if (w == stop) return std::nullopt;
        }
        if (pending.empty()) return std::make_pair(dimension,last);
    }
    return std::nullopt;
}

} // namespace

std::optional<Json::Value> ae_weighted_ranks(const Basis& map, const Powers& grading,
                                            unsigned contact_order) {
    if (grading.empty() || map.empty() || grading.size() > sizeof(Packed) ||
        map.size() > sizeof(Packed) || !contact_order || contact_order > degree_limit)
        return std::nullopt;
    std::vector<int> weights, degrees;
    int needed = 1;
    for (const auto& w : grading) {
        if (w <= 0 || w > degree_limit) return std::nullopt;
        weights.push_back(w.get_ui());
    }
    for (const auto& f : map) {
        if (f.empty()) return std::nullopt;
        mpz_class degree = 0;
        bool low_order = false;
        for (const auto& term : f) {
            const auto& powers = term.first;
            if (powers.size() != weights.size()) return std::nullopt;
            mpz_class current = 0;
            for (size_t i = 0; i < weights.size(); ++i) {
                if (powers[i] < 0) return std::nullopt;
                current += powers[i]*weights[i];
            }
            if (current <= 0 || current > degree_limit || (degree && degree != current))
                return std::nullopt;
            if (!low_order) {
                unsigned order = 0;
                for (const auto& e : powers) order += e.get_ui();  // bounded by current
                low_order = order <= contact_order;
            }
            degree = std::move(current);
        }
        degrees.push_back(degree.get_ui());
        if (low_order) needed = std::max(needed,degrees.back());
    }
    const int largest_degree = *std::max_element(degrees.begin(),degrees.end());
    const int largest_generator = (static_cast<int>(contact_order)-1) *
        *std::max_element(weights.begin(),weights.end()) - *std::min_element(degrees.begin(),degrees.end());
    if (largest_generator + largest_degree > degree_limit) return std::nullopt;
    const Tail tail{largest_degree,largest_generator,needed};
    std::optional<size_t> shift;
    for (size_t j = 0; j < map.size(); ++j)
        if (map[j].size() == 1 && (!shift || degrees[j] < degrees[*shift])) shift = j;

    auto result = [&](int dimension, int w) {
        Json::Value out(Json::objectValue);
        out["finite"] = true;
        out["value"] = std::to_string(dimension);
        out["method"] = "weighted_tangent_ranks";
        out["last_weight"] = w;
        out["contact_order"] = contact_order;
        return out;
    };
    // Narrow boundaries already have cheap exact duals. Estimate the
    // number of fresh columns two target degrees out using the Hilbert
    // series of R/(g), without constructing the monomials.
    bool narrow = false, prefer_scalar = false;
    if (shift && weights.size() > 2 && 3*largest_degree <= degree_limit) {
        std::vector<size_t> counts(3*largest_degree+1);
        counts[0] = 1;
        for (int w : weights)
            for (int k = w; k <= 3*largest_degree; ++k) counts[k] += counts[k-w];
        size_t boundary = 0;
        for (int d : degrees) {
            const int k = 2*largest_degree+d;
            boundary += counts[k]-counts[k-degrees[*shift]];
        }
        // Even a narrow boundary can carry a large inherited dual. Use
        // the largest source layer in the same pilot range as a second
        // estimate. These cutoffs only choose the first exact method.
        const auto largest_layer = *std::max_element(counts.begin(),counts.end());
        prefer_scalar = weights.size() <= 5 && map.size() == weights.size()+1 &&
                        (boundary >= 40 || largest_layer > 64);
        narrow = boundary <= 16 && !prefer_scalar;
    }
    const auto try_selective = [&]() -> std::optional<Json::Value> {
        if (map.size() <= 1) return std::nullopt;
        try {
            size_t axis = shift.value_or(0);
            if (!shift) for (size_t j = 1; j < map.size(); ++j)
                if (degrees[j]*map[j].size() < degrees[axis]*map[axis].size()) axis = j;
            if (prefer_scalar) try {
                WeightedRanks data(map,weights,degrees,true);
                ProjectedRanks projected(data,axis);
                ScalarStaircase scalar(data,projected);
                int total = 0, zeros = 0;
                for (int q = -std::max(largest_degree,scalar.shift); q+scalar.shift <= degree_limit; ++q) {
                    const int part = scalar.piece(q);
                    total += part;
                    zeros = part ? 0 : zeros+1;
                    if (auto end = tail.end(q,zeros)) return result(total,*end);
                }
            } catch (const WorkLimit&) {
                // Restart the vector calculation with independent budgets.
            }
            WeightedRanks ranks(map,weights,degrees,true);
            if (auto certified = selective(ranks,axis,tail))
                return result(certified->first,certified->second);
        } catch (const WorkLimit&) {
            // A bad leading coefficient or exhausted lift has no effect on other routes.
        }
        return std::nullopt;
    };
    if (!narrow) if (auto answer = try_selective()) return answer;
    // A surface projection already has its own independent exact charts.
    if (weights.size() == 2 && degrees.size() == 3) return std::nullopt;
    // The compressed and full matrices have independent work bounds. A
    // declined projection can still use the original complete rank solver.
    for (bool compress : {true,false}) try {
        if (compress && !shift) continue;
        WeightedRanks ranks(map,weights,degrees,compress);
        std::optional<ProjectedRanks> projected;
        if (compress) projected.emplace(ranks,*shift);
        int dimension = 0, zeros = 0;
        for (int w = -largest_degree; w+largest_degree <= degree_limit; ++w) {
            const int part = projected ? projected->piece(w) : ranks.piece(w);
            dimension += part;
            zeros = part ? 0 : zeros+1;
            if (auto end = tail.end(w,zeros)) return result(dimension,*end);
        }
    } catch (const WorkLimit&) {
        continue;
    }
    if (narrow) return try_selective();
    return std::nullopt;
}

}
