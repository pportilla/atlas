#include "ae_line.hpp"
#include "device_rational.hpp"

#include <flint/fmpz_poly.h>
#include <flint/fmpz_poly_factor.h>
#include <algorithm>
#include <numeric>
#include <set>

namespace atlas::local {
namespace {

using Series = std::map<unsigned,mpq_class>;
struct Entry {
    unsigned row, column, degree;
    mpz_class coefficient;
};

// On a line tv all f_j lie in S=Q[[u]], u=t^d. Enlarge the restricted
// target fields to S^p. In the remaining residues 1,...,d-1, the source
// fields are generated over S by t^a (partial_i f)(tv), 0<=a<d.
// A free summand in this quotient forces infinite Q-dimension upstairs.
bool deficient(const std::vector<Series>& columns, unsigned n, unsigned p, unsigned d) {
    const unsigned rows = p*(d-1), cols = n*d;
    if (rows > cols) return true;
    if (rows > 48 || cols > 64) return false;
    std::vector<Entry> terms;
    std::vector<unsigned> heights(rows);
    for (unsigned j = 0; j < p; ++j) {
        mpz_class den = 1;
        for (unsigned i = 0; i < n; ++i)
            for (const auto& pair : columns[j*n+i]) {
                den = lcm(den,pair.second.get_den());
                if (mpz_sizeinbase(den.get_mpz_t(),2) > 4096) return false;
            }
        for (unsigned i = 0; i < n; ++i)
            for (const auto& [e,c] : columns[j*n+i]) if (c != 0) {
                const mpz_class value = c.get_num()*(den/c.get_den());
                for (unsigned a = 0; a < d; ++a) {
                    const unsigned residue = (e+a)%d;
                    if (!residue) continue;
                    const unsigned row = j*(d-1)+residue-1, degree = (e+a)/d;
                    terms.push_back({row,i*d+a,degree,value});
                    heights[row] = std::max(heights[row],degree);
                }
            }
    }
    // Every full minor has degree <= the sum of the row degrees. Test
    // one more distinct rational point than this bound. A rank drop at
    // any smaller set of points, or modulo a prime, would be insufficient.
    const unsigned bound = std::accumulate(heights.begin(),heights.end(),0U);
    if (bound > 128 || (bound+1)*rows*cols > 60000) return false;
    fmpz_mat_t matrix;
    fmpz_mat_init(matrix,rows,cols);
    bool defect = true;
    mpz_class value;
    for (unsigned u = 1; u <= bound+1; ++u) {
        fmpz_mat_zero(matrix);
        for (const auto& t : terms) {
            mpz_ui_pow_ui(value.get_mpz_t(),u,t.degree);
            value *= t.coefficient;
            fmpz_t z;
            fmpz_init_set_readonly(z,value.get_mpz_t());
            auto* entry = fmpz_mat_entry(matrix,t.row,t.column);
            fmpz_add(entry,entry,z);
            fmpz_clear_readonly(z);
        }
        if (rational::rank(matrix) == rows) {
            defect = false;
            break;
        }
    }
    fmpz_mat_clear(matrix);
    return defect;
}

// Use integer directions so restriction is exact without division by a
// component of v. In particular transverse derivatives survive on axes.
bool restricted(const Basis& map, const Powers& v) {
    const unsigned n = v.size(), p = map.size();
    std::vector<Series> derivatives(n*p);
    unsigned d = 0;
    for (unsigned j = 0; j < p; ++j) {
        Series image;
        for (const auto& [e,c] : map[j]) {
            unsigned degree = 0;
            mpz_class product = 1, factor;
            unsigned zero = n;
            bool vanishes = false;
            for (unsigned i = 0; i < n; ++i) if (e[i]) {
                degree += e[i].get_ui();
                if (v[i] == 0) {
                    if (e[i] > 1 || zero != n) { vanishes = true; break; }
                    zero = i;
                } else {
                    mpz_pow_ui(factor.get_mpz_t(),v[i].get_mpz_t(),e[i].get_ui());
                    product *= factor;
                }
            }
            if (vanishes) continue;
            const mpq_class coefficient = c*product;
            if (zero < n) {
                derivatives[j*n+zero][degree-1] += coefficient;
            } else {
                image[degree] += coefficient;
                for (unsigned i = 0; i < n; ++i) if (e[i])
                    derivatives[j*n+i][degree-1] += coefficient*e[i]/v[i];
            }
        }
        for (const auto& [e,c] : image) if (c != 0) d = std::gcd(d,e);
        if (d == 1) return false;
    }
    // A constant restriction lies in every such subring.
    return deficient(derivatives,n,p,d ? d : 2);
}

// On a binary source an exceptional direction can be a zero of a
// homogeneous part of an output. Extract rational linear factors only.
void directions(const Series& form, std::set<Powers>& lines) {
    if (form.size() < 2) return;
    mpz_class den = 1;
    for (const auto& t : form) den = lcm(den,t.second.get_den());
    if (mpz_sizeinbase(den.get_mpz_t(),2) > 512) return;
    fmpz_poly_t poly;
    fmpz_poly_init(poly);
    for (const auto& [e,c] : form) {
        const mpz_class value = c.get_num()*(den/c.get_den());
        fmpz_t z;
        fmpz_init_set_readonly(z,value.get_mpz_t());
        fmpz_poly_set_coeff_fmpz(poly,e,z);
        fmpz_clear_readonly(z);
    }
    fmpz_poly_factor_t factors;
    fmpz_poly_factor_init(factors);
    fmpz_poly_factor(factors,poly);
    for (slong i = 0; i < factors->num; ++i) {
        const auto* factor = factors->p+i;
        if (fmpz_poly_degree(factor) != 1 || fmpz_is_zero(factor->coeffs)) continue;
        Powers v(2);
        fmpz_get_mpz(v[0].get_mpz_t(),factor->coeffs+1);
        fmpz_get_mpz(v[1].get_mpz_t(),factor->coeffs);
        v[1] = -v[1];
        if (mpz_sizeinbase(v[0].get_mpz_t(),2) <= 64 && mpz_sizeinbase(v[1].get_mpz_t(),2) <= 64)
            lines.insert(std::move(v));
    }
    fmpz_poly_factor_clear(factors);
    fmpz_poly_clear(poly);
}
} // namespace

bool ae_line_obstruction(const Basis& map, size_t n, bool oblique) {
    if (n < 2 || n > 8 || map.size() > 8 || (oblique && n != 2)) return false;
    // On a coordinate line there is at most one surviving monomial of
    // each degree per component. Compute all gcds before forming any
    // polynomial matrices. Oblique restrictions can have cancellations.
    unsigned orders[8]{};
    size_t terms = 0;
    for (const auto& f : map) for (const auto& [e,c] : f) {
        if (++terms > 128 || mpz_sizeinbase(c.get_num_mpz_t(),2) > 512 ||
            mpz_sizeinbase(c.get_den_mpz_t(),2) > 512) return false;
        unsigned degree = 0;
        size_t axis = 0;
        for (size_t i = 0; i < n; ++i) if (e[i]) {
            if (e[i] > 64-degree) return false;
            axis = degree ? n : i;
            degree += e[i].get_ui();
        }
        if (!degree) return false;
        if (axis < n) orders[axis] = std::gcd(orders[axis],degree);
    }
    if (!oblique) {
        for (size_t i = 0; i < n; ++i) {
            if (orders[i] == 1) continue;
            Powers axis(n);
            axis[i] = 1;
            if (restricted(map,axis)) return true;
        }
    } else {
        std::set<Powers> lines{{1,1},{1,-1}};
        for (const auto& f : map) {
            std::map<unsigned,Series> forms;
            for (const auto& [e,c] : f) {
                const unsigned k = e[0].get_ui()+e[1].get_ui();
                if (k <= 16) forms[k][e[1].get_ui()] = c;
            }
            for (const auto& t : forms) directions(t.second,lines);
        }
        for (const auto& v : lines) if (restricted(map,v)) return true;
    }
    return false;
}
}
