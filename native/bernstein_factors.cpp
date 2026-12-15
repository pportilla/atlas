// Linear separation of polynomial germs for Bernstein–Sato products.
#include "bernstein_factors.hpp"
#include "device_rational.hpp"
#include "local_monomial.hpp"
#include "primary_decomposition.hpp"
#include <algorithm>
#include <numeric>

namespace atlas::bernstein {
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

static Q evaluate(const Terms& f, const Row& point) {
    Q value = 0;
    for (const auto& [e, c] : f) {
        Q term = c;
        for (size_t j = 0; term && j < point.size(); ++j)
            if (e[j]) term *= rational_power(point[j], e[j]);
        value += term;
    }
    return value;
}

bool is_unit(const Terms& f, const Row& point) {
    return evaluate(f,point) != 0;
}

namespace {
// The coefficient vectors of grad(g) span the smallest space of
// linear forms in which g can be written. Its annihilator consists
// exactly of constant directions with zero directional derivative.
Matrix gradient_rows(const Terms& g, size_t width) {
    std::map<Powers, Row> rows;
    for (const auto& [e, c] : g) {
        auto m = e;
        for (size_t i = 0; i < width; ++i) if (e[i]) {
            --m[i];
            rows.try_emplace(m, width).first->second[i] = c * e[i];
            ++m[i];
        }
    }
    Matrix result;
    for (auto& [m, row] : rows) result.push_back(std::move(row));
    return result;
}

// Return pivot columns and optionally the support of each row of
// the echelon form. Only these incidences are needed for separation.
using Indices = std::vector<size_t>;
Indices pivots(const Matrix& rows, bool transpose, std::vector<Indices>* supports = nullptr) {
    const size_t height = transpose ? rows.front().size() : rows.size();
    const size_t width = transpose ? rows.size() : rows.front().size();
    rational::Echelon matrix(height, width), reduced(height, width);
    for (size_t i = 0; i < rows.size(); ++i) {
        Z den = 1;
        for (const auto& c : rows[i])
            mpz_lcm(den.get_mpz_t(), den.get_mpz_t(), c.get_den_mpz_t());
        for (size_t j = 0; j < rows[i].size(); ++j) if (rows[i][j]) {
            const Z value = (den / rows[i][j].get_den()) * rows[i][j].get_num();
            fmpz_set_mpz(fmpz_mat_entry(matrix.numerators, transpose ? j : i, transpose ? i : j),
                         value.get_mpz_t());
        }
    }
    const slong rank = rational::rref(reduced.numerators, reduced.den, matrix.numerators);
    Indices result;
    for (slong i = 0; i < rank; ++i) {
        Indices support;
        for (size_t j = 0; j < width; ++j)
            if (!fmpz_is_zero(fmpz_mat_entry(reduced.numerators, i, j))) support.push_back(j);
        if (support.empty()) throw std::logic_error("A pivot row cannot be empty.");
        result.push_back(support.front());
        if (supports) supports->push_back(std::move(support));
    }
    return result;
}

Terms restrict_to_axes(const Terms& g, const Indices& axes, const Row& point) {
    std::vector<bool> keep(point.size());
    for (size_t j : axes) keep[j] = true;
    Terms result;
    for (const auto& [e, c] : g) {
        Q value = c;
        for (size_t j = 0; value && j < point.size(); ++j)
            if (!keep[j] && e[j]) value *= rational_power(point[j], e[j]);
        if (!value) continue;
        Powers m;
        for (size_t j : axes) m.push_back(e[j]);
        result[m] += value;
        if (!result[m]) result.erase(m);
    }
    return result;
}
} // namespace

bool spans_point_ideal(const Terms& f, const std::vector<Terms>& generators, const Row& point) {
    // By Nakayama it suffices to span the cotangent space.
    const size_t n = point.size();
    if (!n || generators.size()+1 < n) return false;
    Matrix rows;
    auto append = [&](const Terms& g) {
        auto& row = rows.emplace_back(n);
        for (size_t j = 0; j < n; ++j) {
            Terms derivative;
            for (const auto& [e,c] : g) if (e[j]) {
                Powers a(e);
                --a[j];
                derivative.emplace(std::move(a),c*e[j]);
            }
            row[j] = evaluate(derivative,point);
        }
    };
    append(f);
    for (const auto& g : generators) append(g);
    return pivots(rows,false).size() == n;
}

// If two coordinates u,v occur only through H(x)(a u^2+b v^2)
// with a,b nonzero and both coordinates vanish at the point, an
// invertible complex linear change turns this into a H(x) u v. All
// coefficients used in elimination stay rational. Proportional
// coefficient polynomials are independent of BOTH paired axes.
void pair_squares(Terms& f, const Row& point) {
    if (f.size() < 2 || f.size() > 4096 || point.size() > 128) return;
    std::map<Terms, size_t> unmatched;
    std::vector<std::pair<size_t,size_t>> pairs;
    for (size_t j = 0; j < point.size(); ++j) {
        if (point[j]) continue;
        Terms coefficient;
        for (const auto& [e,c] : f) if (e[j]) {
            if (e[j] != 2) {
                coefficient.clear();
                break;
            }
            auto m = e;
            m[j] = 0;
            coefficient.emplace(std::move(m), c);
        }
        if (coefficient.empty()) continue;
        const Q lc = coefficient.begin()->second;
        for (auto& [m,c] : coefficient) c /= lc;
        const auto [it, fresh] = unmatched.try_emplace(std::move(coefficient), j);
        if (fresh) continue;
        pairs.emplace_back(it->second, j);
        unmatched.erase(it);
    }
    if (pairs.empty()) return;
    // In each pair retain the first square's coefficient. The
    // disjoint changes commute even for products of such blocks.
    Terms out;
    for (const auto& [e,c] : f) {
        auto m = e;
        bool keep = true;
        for (const auto& [i,j] : pairs) {
            if (e[j]) {
                keep = false;
                break;
            }
            if (e[i]) m[i] = m[j] = 1;
        }
        if (keep) out.emplace(std::move(m), c);
    }
    f.swap(out);
}

std::vector<Germ> independent_factors(const Terms& f, const Row& point) {
    // Limit preprocessing to avoid a large factorization or dense matrix
    // on an input which may have a much smaller direct local test.
    if (f.size() > 4096 || point.size() > 128 || local::max_total_degree(f) > 128) return {};
    auto factors = primary::factors(f, point.size());
    const size_t count = factors.size();
    factors.erase(std::remove_if(factors.begin(), factors.end(), [&](const auto& factor) {
        return is_unit(factor.first, point);
    }), factors.end());
    if (factors.empty()) return {};

    Matrix rows;
    Indices owner;
    for (size_t i = 0; i < factors.size(); ++i) {
        for (auto& row : gradient_rows(factors[i].first, point.size())) {
            rows.push_back(std::move(row));
            owner.push_back(i);
        }
    }
    if (rows.empty()) return {};

    // Express every covector in one common column basis. Factors
    // involving a common basis element must lie in the same block.
    std::vector<Indices> supports;
    const auto basis = pivots(rows, true, &supports);
    Indices block(factors.size());
    std::iota(block.begin(), block.end(), 0);
    for (const auto& support : supports) {
        const size_t target = block[owner[support.front()]];
        for (size_t j : support) {
            const size_t other = block[owner[j]];
            if (other != target) std::replace(block.begin(), block.end(), other, target);
        }
    }
    std::map<size_t, Matrix> spaces;
    for (size_t j : basis) spaces[block[owner[j]]].push_back(std::move(rows[j]));
    const bool direct = spaces.size() == 1 && basis.size() == point.size() && count == factors.size();

    std::vector<Germ> result;
    for (const auto& [id, space] : spaces) {
        // A nonsingular coordinate minor gives an affine slice through
        // the point on which the block's forms are coordinates. There
        // is no need to expand a dense change of variables.
        const auto axes = pivots(space, false);
        if (axes.size() != space.size()) throw std::logic_error("Singular Bernstein factor slice.");
        Germ part;
        part.power = 0;
        for (size_t i = 0; i < factors.size(); ++i) if (block[i] == id) {
            const Z exponent = factors[i].second;
            part.power = std::gcd(part.power, exponent.get_ui());
        }
        if (direct && part.power == 1) return {};
        for (size_t j : axes) part.point.push_back(point[j]);
        part.f.emplace(Powers(axes.size()), 1);
        for (size_t i = 0; i < factors.size(); ++i) if (block[i] == id) {
            const auto restricted = restrict_to_axes(factors[i].first, axes, point);
            const auto power = primary::power(restricted, factors[i].second / part.power, axes.size());
            part.f = primary::multiply(part.f, power);
        }
        result.push_back(std::move(part));
    }
    return result;
}
} // namespace atlas::bernstein
