#include "ae_filtered_surface.hpp"
#include "device_matrix.hpp"
#include "device_rational.hpp"
#include "local_monomial.hpp"
#include "local_point_quotient.hpp"
#include "local_quotient_jets.hpp"
#include "primary_decomposition.hpp"
#include "polynomial_gcd.hpp"
#include "sparse_flint.hpp"
#include <flint/ulong_extras.h>

#include <algorithm>
#include <array>
#include <limits>

namespace atlas::local {
namespace {

struct Limit {};
constexpr ulong prime = 65521;
constexpr int degree_limit = 512;
using Form = std::vector<ulong>; // homogeneous, entry i is the coefficient of x^i y^(d-i)
int degree(const Form& f) { return static_cast<int>(f.size()) - 1; }
const Polynomial one{{Powers{0, 0}, 1}};

struct Work {
    size_t products = 80000000, cells = 18000000;
    static void charge(size_t& left, size_t cost) {
        if (cost > left) throw Limit{};
        left -= cost;
    }
    Form product(const Form& a, const Form& b) {
        Form result(degree(a) + degree(b) + 1);
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i]) {
                charge(products, b.size());
                for (size_t j = 0; j < b.size(); ++j) {
                    if constexpr (sizeof(ulong) >= 8) result[i + j] += a[i] * b[j];
                    else result[i + j] = (result[i + j] + (a[i] * b[j]) % prime) % prime;
                }
            }
        // At most degree_limit+1 products, each below 2^32.
        for (auto& c : result)
            c %= prime;
        return result;
    }
};

struct Matrix {
    nmod_mat_t value;
    Matrix(int rows, int cols, Work& work) {
        const size_t size = static_cast<size_t>(rows) * cols;
        if (size > 400000) throw Limit{};
        Work::charge(work.cells, size);
        nmod_mat_init(value, rows, cols, prime);
    }
    ~Matrix() { nmod_mat_clear(value); }
    void place(int row, int offset, const Form& f) {
        std::copy(f.begin(), f.end(), &nmod_mat_entry(value, row, offset));
    }
    int rank() const { return modular::rank(value); }
};

int order(const Polynomial& f) {
    if (f.empty()) throw Limit{};
    int d = std::numeric_limits<int>::max();
    for (const auto& t : f)
        d = std::min(d, int(total_degree(t.first).get_ui()));
    return d;
}

Polynomial initial(const Polynomial& f) {
    const int d = order(f);
    Polynomial result;
    for (const auto& [e, c] : f)
        if (total_degree(e) == d) result.emplace(e, c);
    return result;
}

// Forms may be scaled independently over QQ. Primitive integral coefficients
// give an integral matrix even when an input denominator is divisible by p.
Form residues(const Polynomial& f) {
    const int d = order(f);
    mpz_class den = 1, content = 0;
    for (const auto& [e, c] : f)
        den = lcm(den, c.get_den());
    std::vector<mpz_class> coefficients(d + 1);
    for (const auto& [e, c] : f) {
        auto& z = coefficients[e[0].get_ui()];
        z = c.get_num() * (den / c.get_den());
        content = gcd(content, z);
    }
    Form result(d + 1);
    for (int i = 0; i <= d; ++i) {
        mpz_divexact(coefficients[i].get_mpz_t(), coefficients[i].get_mpz_t(), content.get_mpz_t());
        result[i] = mpz_fdiv_ui(coefficients[i].get_mpz_t(), prime);
    }
    return result;
}

bool parameters(const Form& a, const Form& b, Work& work) {
    // At degree deg(a)+deg(b)-1 this is the binary resultant matrix.
    const int da = degree(a), db = degree(b);
    Matrix m(da + db, da + db, work);
    for (int i = 0; i < db; ++i)
        m.place(i, i, a);
    for (int i = 0; i < da; ++i)
        m.place(db + i, i, b);
    return m.rank() == da + db;
}

void subtract(Polynomial& lhs, const Polynomial& rhs, const mpq_class& factor) {
    for (const auto& [e, c] : rhs) {
        auto& value = lhs[e];
        value -= factor * c;
        if (!value) lhs.erase(e);
    }
}

// Constant changes of generators preserve their span over the target ring.
// A cancellation can raise the order and reveal an independent initial form.
Basis independent_generators(const Basis& rows) {
    std::map<Powers, Polynomial> pivots;
    for (auto row : rows)
        while (!row.empty()) {
            const auto term = std::min_element(row.begin(), row.end(), [](const auto& a, const auto& b) {
                const auto da = total_degree(a.first), db = total_degree(b.first);
                return da != db ? da < db : a.first < b.first;
            });
            const auto key = term->first;
            const mpq_class coefficient = term->second;
            auto found = pivots.find(key);
            if (found == pivots.end()) {
                for (auto& t : row)
                    t.second /= coefficient;
                pivots.emplace(key, std::move(row));
                break;
            }
            subtract(row, found->second, coefficient);
        }
    Basis result;
    for (auto& pivot : pivots)
        result.push_back(std::move(pivot.second));
    return result;
}

// Solve for a combination of the columns over QQ, setting the free
// coefficients to zero. A pivot in the augmented column is inconsistent.
std::optional<std::vector<mpq_class>> combination(const Basis& forms, const Polynomial& target, int d) {
    const int columns = forms.size();
    if (!columns) return std::nullopt;
    fmpz_mat_t matrix, reduced;
    fmpz_mat_init(matrix, d + 1, columns + 1);
    fmpz_mat_init(reduced, d + 1, columns + 1);
    fmpz_t denominator;
    fmpz_init(denominator);
    // Each column may be cleared separately if the solution is rescaled.
    std::vector<mpz_class> scales(columns + 1, 1);
    for (int j = 0; j <= columns; ++j) {
        const auto& f = j == columns ? target : forms[j];
        for (const auto& t : f)
            scales[j] = lcm(scales[j], t.second.get_den());
        for (const auto& [e, c] : f) {
            mpz_class z = c.get_num() * (scales[j] / c.get_den());
            fmpz_set_mpz(fmpz_mat_entry(matrix, e[0].get_ui(), j), z.get_mpz_t());
        }
    }
    const int rank = rational::rref(reduced, denominator, matrix);
    std::optional<std::vector<mpq_class>> solution(std::in_place, columns);
    int pivot = 0;
    for (int i = 0; i < rank; ++i) {
        while (pivot < columns && fmpz_is_zero(fmpz_mat_entry(reduced, i, pivot)))
            ++pivot;
        if (pivot == columns) {
            solution.reset();
            break;
        }
        mpq_class ratio;
        fmpz_get_mpz(ratio.get_num_mpz_t(), fmpz_mat_entry(reduced, i, columns));
        fmpz_get_mpz(ratio.get_den_mpz_t(), denominator);
        ratio.canonicalize();
        (*solution)[pivot] = ratio * scales[pivot] / scales[columns];
        ++pivot;
    }
    fmpz_clear(denominator);
    fmpz_mat_clear(reduced);
    fmpz_mat_clear(matrix);
    return solution;
}

Polynomial bounded_product(const Polynomial& a, const Polynomial& b) {
    if (a.size() * b.size() > 16384 || max_total_degree(a) + max_total_degree(b) > 96) throw Limit{};
    auto product = primary::multiply(a, b);
    for (const auto& t : product)
        if (mpz_sizeinbase(t.second.get_num_mpz_t(), 2) > 4096 ||
            mpz_sizeinbase(t.second.get_den_mpz_t(), 2) > 4096)
            throw Limit{};
    return product;
}

// Subtract actual target multiples whenever their initial forms cancel a
// generator's full lowest part. The other generators stay in the module,
// so every such replacement is invertible, including in the completion.
Basis reduce_generators(const Basis& target, Basis rows, bool coordinates = false) {
    rows = independent_generators(rows);
    Basis kept;
    while (!rows.empty()) {
        auto least = std::min_element(rows.begin(), rows.end(),
                                      [](const auto& a, const auto& b) { return order(a) < order(b); });
        auto row = std::move(*least);
        rows.erase(least);
        const int d = order(row);
        const auto& multipliers = coordinates ? kept : target;
        if (d > 32 || multipliers.empty()) {
            kept.push_back(std::move(row));
            continue;
        }
        Basis products, heads;
        auto collect = [&](auto&& self, const Polynomial& value, int needed, size_t first) -> void {
            if (!needed) {
                if (products.size() >= 64) throw Limit{};
                products.push_back(value);
                heads.push_back(initial(value));
                return;
            }
            for (size_t j = first; j < multipliers.size(); ++j) {
                const int gap = needed - order(multipliers[j]);
                if (gap >= 0) self(self, bounded_product(value, multipliers[j]), gap, j);
            }
        };
        if (coordinates)
            collect(collect, one, d, 0);
        else
            for (const auto& g : kept)
                if (order(g) <= d) collect(collect, g, d - order(g), 0);
        if (auto coefficients = combination(heads, initial(row), d)) {
            for (size_t j = 0; j < products.size(); ++j)
                if ((*coefficients)[j] != 0) subtract(row, products[j], (*coefficients)[j]);
            if (!row.empty()) rows.push_back(std::move(row));
        } else
            kept.push_back(std::move(row));
    }
    return kept;
}

struct JacobianRow {
    std::array<Polynomial, 2> derivative;
    Polynomial divisor = one, quotient;
    explicit JacobianRow(const Polynomial& f) : quotient(f) {
        auto partials = partial_derivatives(f, 2);
        derivative = {std::move(partials[0]), std::move(partials[1])};
        const auto& first = derivative[0].empty() ? derivative[1] : derivative[0];
        auto head = initial(first);
        if (!order(head)) return;
        // A homogeneous common divisor divides this initial form. Its gcd
        // with both full partials retains precisely the homogeneous factors.
        SparseLexRing ring(2);
        PolyValue common(ring.ctx), next(ring.ctx), current(ring.ctx);
        ring.write(common.p, head);
        for (const auto& partial : derivative)
            if (!partial.empty()) {
                ring.write(current.p, partial);
                monic_polynomial_gcd(next.p, common.p, current.p, ring.ctx);
                if (fmpq_mpoly_is_one(next.p, ring.ctx)) return;
                fmpq_mpoly_swap(common.p, next.p, ring.ctx);
            }
        divisor = ring.read(common.p);
        for (Polynomial* entry : {&derivative[0], &derivative[1], &quotient}) {
            auto divided = primary::divides(*entry, divisor, 2);
            if (!divided) throw Limit{};
            *entry = std::move(*divided);
        }
    }
};

// In degree d, multiples of D have shifts 0 through d-deg(D).
// Terms with larger x exponent than their last head must be kept, also
// when D is divisible by y. All row operations here are over the prime field.
void reduce_mod_divisor(Form& f, const Form& divisor, int head, ulong inverse) {
    for (int shift = degree(f) - degree(divisor); shift >= 0; --shift) {
        const ulong value = (f[head + shift] * inverse) % prime;
        if (!value) continue;
        for (int j = 0; j <= head; ++j)
            f[shift + j] = (f[shift + j] + (prime - value) * divisor[j]) % prime;
    }
}

std::vector<Form> powers(const Form& f, int largest, Work& work) {
    std::vector<Form> result{{1}};
    while (int(result.size()) <= largest)
        result.push_back(work.product(f, result.back()));
    return result;
}

struct Restriction {
    int length, relation_order;
};

std::optional<Restriction> restrict_to_divisor(const Form& divisor, const Form& u, const Form& v,
                                               Work& work) {
    const int m = degree(divisor), a = degree(u), b = degree(v), r = m * a;
    if (r > 128 || (r - 1) * b > degree_limit || !parameters(divisor, u, work)) return std::nullopt;
    // R/(D) is free of rank r over QQ[[u]]. Test the r powers of v for
    // independence over QQ(u) on initial forms. Within one degree residue,
    // use powers of u to place the vectors in a common homogeneous piece.
    auto up = powers(u, (r - 1) * b / a, work);
    auto vp = powers(v, r - 1, work);
    int head = m;
    while (!divisor[head])
        --head;
    const ulong inverse = n_invmod(divisor[head], prime);
    for (int residue = 0; residue < a; ++residue) {
        std::vector<int> exponents;
        for (int i = 0; i < r; ++i)
            if ((i * b) % a == residue) exponents.push_back(i);
        if (exponents.empty()) continue;
        const int weight = b * exponents.back();
        Matrix mat(exponents.size(), weight + 1, work);
        for (size_t i = 0; i < exponents.size(); ++i) {
            const int k = exponents[i];
            auto product = work.product(vp[k], up[(weight - k * b) / a]);
            reduce_mod_divisor(product, divisor, head, inverse);
            mat.place(i, 0, product);
        }
        // Independence mod p is valid if the marked head of D reduces
        // coefficients without loss of rank of its multiples. Any nonzero
        // homogeneous D has exactly max(0,weight-m+1) independent shifts.
        if (mat.rank() != static_cast<int>(exponents.size())) return std::nullopt;
    }
    const int twice = a * 2, difference = r * (b * (r - 1) - (m + a - 2));
    if (difference < 0 || difference % twice) return std::nullopt;
    return Restriction{difference / twice, r * b};
}

class Pullbacks {
    const std::array<Form, 3>& components;
    Work& work;
    using Exponent = std::array<int, 3>;
    std::map<Exponent, Form> cache{{Exponent{0, 0, 0}, Form{1}}};

public:
    Pullbacks(const std::array<Form, 3>& f, Work& w) : components(f), work(w) {}
    const Form& image(Exponent e) {
        if (auto found = cache.find(e); found != cache.end()) return found->second;
        int j = 0;
        while (!e[j])
            ++j;
        auto parent = e;
        --parent[j];
        auto next = work.product(components[j], image(parent));
        Work::charge(work.cells, next.size());
        return cache.emplace(e, std::move(next)).first->second;
    }
};

std::optional<int> residual_length(const std::array<Form, 3>& f, const Basis& generators, int omitted,
                                   int parameter_a, int parameter_b, Work& work,
                                   const Polynomial* restricted = nullptr, int omit_axis = -1) {
    std::vector<Form> seeds;
    for (const auto& g : generators)
        seeds.push_back(residues(initial(g)));
    const size_t restricted_index = seeds.size();
    if (restricted && !restricted->empty()) seeds.push_back(residues(initial(*restricted)));
    Pullbacks pullbacks(f, work);
    const int a = degree(f[0]), b = degree(f[1]), c = degree(f[2]);
    int length = 0, zeros = 0;
    bool kernel_seen = false;
    const int tail = std::max(parameter_a, parameter_b);
    for (int q = 0; q <= std::min(degree_limit, omitted + tail - 1); ++q) {
        struct Row {
            size_t seed;
            std::array<int, 3> exponent;
        };
        std::vector<Row> rows;
        for (size_t s = 0; s < seeds.size(); ++s) {
            const int available = q - degree(seeds[s]);
            for (int k = 0; k * c <= available; ++k)
                for (int j = 0; j * b + k * c <= available; ++j) {
                    const int rest = available - j * b - k * c;
                    if (rest % a == 0) {
                        const std::array<int, 3> exp{rest / a, j, k};
                        if (s != restricted_index || exp[omit_axis] == 0) rows.push_back({s, exp});
                    }
                }
        }
        Matrix mat(rows.size(), q + 1, work);
        for (size_t i = 0; i < rows.size(); ++i)
            mat.place(i, 0, work.product(seeds[rows[i].seed], pullbacks.image(rows[i].exponent)));
        const int rank = mat.rank();
        if (rank != std::min(static_cast<int>(rows.size()), q + 1)) return std::nullopt;
        // An earlier dependency could create a later pivot on cancellation.
        // Once one occurs, accept only degrees proved surjective.
        if (kernel_seen && rank < q + 1) return std::nullopt;
        kernel_seen |= rank < static_cast<int>(rows.size());
        length += q + 1 - rank;
        zeros = rank == q + 1 ? zeros + 1 : 0;
        if (zeros >= tail && q >= parameter_a + parameter_b - 2 && q - zeros + 1 <= omitted) return length;
    }
    return std::nullopt;
}

// The two columns of the divided Jacobian are exact syzygies among its
// signed minors. When their initial matrix has grade-two minors as well,
// Hilbert--Burch generates all initial syzygies by those two liftable
// columns. Successive cancellation then gives the same graded quotient.
std::optional<int> minor_colength(const Basis& minors, const std::array<int, 3>& row_orders, Work& work) {
    const Powers origin(2);
    for (const auto& g : minors)
        if (g.count(origin)) return 0;
    const int total = row_orders[0] + row_orders[1] + row_orders[2];
    const int q = 2 * total;
    std::vector<Form> heads;
    int rows = 0;
    int numerator = 2 * total * total;
    for (int j = 0; j < 3; ++j) {
        const int expected = total - row_orders[j];
        numerator -= expected * expected;
        if (!minors[j].empty() && order(minors[j]) == expected) {
            heads.push_back(residues(initial(minors[j])));
            rows += q - expected + 1;
        }
    }
    Matrix matrix(rows, q + 1, work);
    int row = 0;
    for (const auto& g : heads)
        for (int i = 0; i + degree(g) <= q; ++i)
            matrix.place(row++, i, g);
    if (matrix.rank() == q + 1) return numerator / 2;
    // A small exact jet can handle a degeneration of the initial minors.
    if (auto local = finite_point_jet_heads(minors, PointRow(2), false)) {
        auto result = monomial_point_quotient(2, *local, false).dimension;
        if (result && result->fits_sint_p()) return result->get_si();
    }
    return std::nullopt;
}

std::optional<int> solve(const Basis& map) {
    Work work;
    std::array<Form, 3> f;
    std::vector<JacobianRow> jacobian;
    for (int j = 0; j < 3; ++j) {
        f[j] = residues(initial(map[j]));
        jacobian.emplace_back(map[j]);
    }
    std::array<int, 3> row_orders;
    Basis minors;
    for (int j = 0; j < 3; ++j) {
        row_orders[j] = degree(f[j]) - 1 - order(jacobian[j].divisor);
        const auto& u = jacobian[(j + 1) % 3].derivative;
        const auto& v = jacobian[(j + 2) % 3].derivative;
        auto minor = primary::multiply(u[0], v[1]);
        subtract(minor, primary::multiply(u[1], v[0]), 1);
        minors.push_back(std::move(minor));
    }
    if (std::all_of(minors.begin(), minors.end(), [](const auto& g) { return g.empty(); }))
        return std::nullopt;
    int a = 0, b = 0;
    for (int j = 0; j < 3; ++j) {
        const int k = (j + 1) % 3;
        if ((!a || std::max(degree(f[j]), degree(f[k])) < std::max(a, b)) && parameters(f[j], f[k], work)) {
            a = degree(f[j]);
            b = degree(f[k]);
        }
    }
    if (!a) return std::nullopt;
    int sum = 0, omitted = degree_limit + 1;
    Basis generators;
    for (int j = 0; j < 3; ++j) {
        const auto& row = jacobian[j];
        const int m = order(row.divisor);
        if (!m) {
            generators.push_back(minors[j]);
            continue;
        }
        auto divisor = residues(row.divisor);
        const auto& u = f[(j + 1) % 3];
        const auto& v = f[(j + 2) % 3];
        auto cert = restrict_to_divisor(divisor, u, v, work);
        if (!cert) cert = restrict_to_divisor(divisor, v, u, work);
        if (!cert) return std::nullopt;
        sum += cert->length;
        if (!minors[j].empty()) {
            omitted = std::min(omitted, cert->relation_order - m + order(minors[j]));
            generators.push_back(primary::multiply(row.quotient, minors[j]));
        }
    }
    auto residual = residual_length(f, reduce_generators(map, std::move(generators)), omitted, a, b, work);
    if (!residual &&
        std::all_of(jacobian.begin(), jacobian.end(), [](const auto& row) { return row.divisor == one; })) {
        // Replace f_s*minor_s by the weighted Euler sum, keeping minor_s
        // over just the other target coordinates. The coefficient of the
        // replaced row is a nonzero constant. Exact for mixed degrees too.
        int axis = 0;
        for (int j = 1; j < 3; ++j)
            if (degree(f[j]) > degree(f[axis])) axis = j;
        Basis unrestricted;
        Polynomial euler;
        for (int j = 0; j < 3; ++j) {
            subtract(euler, primary::multiply(map[j], minors[j]), -degree(f[j]));
            if (j != axis) unrestricted.push_back(minors[j]);
        }
        unrestricted.push_back(std::move(euler));
        residual = residual_length(f, reduce_generators(map, std::move(unrestricted)), omitted, a, b, work,
                                   &minors[axis], axis);
    }
    if (!residual) return std::nullopt;
    // The target image is inside the ideal of minors. Its proved finite
    // colength forces that ideal to be the unit ideal or have grade two.
    // Hilbert--Burch identifies the reduced Jacobian cokernel with it.
    auto missing = minor_colength(minors, row_orders, work);
    if (!missing || *missing > *residual) return std::nullopt;
    return sum + *residual - *missing;
}
} // namespace

std::optional<Json::Value> ae_filtered_surface(const Basis& input) {
    if (input.size() != 3) return std::nullopt;
    for (const auto& f : input) {
        if (f.empty() || f.size() > 256 || f.count(Powers(2))) return std::nullopt;
        for (const auto& [e, c] : f)
            if (e.size() != 2 || total_degree(e) > 32 || mpz_sizeinbase(c.get_num_mpz_t(), 2) > 512 ||
                mpz_sizeinbase(c.get_den_mpz_t(), 2) > 512)
                return std::nullopt;
    }
    try {
        auto value = solve(input);
        if (!value) {
            auto basis = reduce_generators({}, input, true);
            if (basis.size() == 3 && basis != input) value = solve(basis);
        }
        if (value) {
            Json::Value out;
            out["method"] = "filtered_projection_ranks";
            out["finite"] = true;
            out["value"] = std::to_string(*value);
            return out;
        }
    } catch (const Limit&) {
        // An unavailable rank certificate leaves the preceding jet bound valid.
    }
    return std::nullopt;
}
} // namespace atlas::local
