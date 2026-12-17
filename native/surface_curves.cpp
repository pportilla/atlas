#include "surface_curves.hpp"
#include "device_rational.hpp"
#include "local_io.hpp"
#include "rational_sparse_json.hpp"

namespace atlas::surface {
using namespace local;

void unweighted(V &vertex) {
    vertex["genus"] = V();
    vertex["self_intersection"] = V();
}

static V exact(const Z &n) { return n.fits_slong_p() ? V(Json::Int64(n.get_si())) : V(n.get_str()); }

void weights(V &vertex, const Z &genus, const Z &square) {
    if (genus < 0 || square >= 0)
        throw std::logic_error("Invalid intersection data for a contracted smooth curve.");
    vertex["genus"] = exact(genus);
    vertex["self_intersection"] = exact(square);
}

Fan::Fan(const V &request) {
    for (const auto &ray : request["rays"])
        rays.push_back(sparse_json::read_exponents(ray, 3));
    for (const auto &item : request["charts"]) {
        Chart chart;
        for (unsigned j = 0; j < 3; ++j)
            chart.cone[j] = item["rays"][j].asUInt();
        if (item.isMember("strict")) {
            for (const auto &[e, c] : decode_row(item["strict"].asString(), 3))
                chart.strict.push_back(e);
        } else {
            for (const auto &e : item["powers"])
                chart.strict.push_back(sparse_json::read_exponents(e, 3));
        }
        for (const auto &pair : item["boundary"])
            labels.try_emplace(pair[1].asString(), charts.size(), pair[0].asUInt());
        for (unsigned j = 0; j < 3; ++j) {
            unsigned i = chart.cone[j];
            for (unsigned k = 0; k < 3; ++k)
                if (k != j)
                    stars[i][chart.cone[k]].push_back(charts.size());
            for (const auto &e : chart.strict) {
                auto &m = minimum.try_emplace(i, e[j]).first->second;
                m = std::min(m, e[j]);
            }
        }
        charts.push_back(std::move(chart));
    }
}

// Dual basis of a smooth maximal cone. Columns of the input are its rays.
static std::array<Powers, 3> dual(const std::vector<Powers> &rays, const std::array<unsigned, 3> &cone) {
    rational::Echelon input(3, 6), output(3, 6);
    for (unsigned i = 0; i < 3; ++i) {
        for (unsigned j = 0; j < 3; ++j)
            fmpz_set_mpz(fmpz_mat_entry(input.numerators, i, j), rays.at(cone[j])[i].get_mpz_t());
        fmpz_one(fmpz_mat_entry(input.numerators, i, 3 + i));
    }
    rational::rref(output.numerators, output.den, input.numerators);
    Z den;
    fmpz_get_mpz(den.get_mpz_t(), output.den);
    std::array<Powers, 3> result;
    for (unsigned i = 0; i < 3; ++i) {
        if (!fmpz_equal(fmpz_mat_entry(output.numerators, i, i), output.den))
            throw std::invalid_argument("Singular chart cone.");
        for (unsigned j = 0; j < 3; ++j) {
            Z z;
            fmpz_get_mpz(z.get_mpz_t(), fmpz_mat_entry(output.numerators, i, 3 + j));
            if (z % den != 0)
                throw std::invalid_argument("Nonregular chart cone.");
            result[i].push_back(z / den);
        }
    }
    return result;
}

static Z pairing(const Powers &u, const Powers &v) { return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]; }

// On V(i,j) the two other rays meet the curve once at its endpoints.
// The principal characters then give sum_v (D_v . V(i,j)) v = 0.
Fan::Degrees Fan::wall(unsigned i, unsigned j) const {
    const auto &adjacent = stars.at(i).at(j);
    if (adjacent.size() != 2)
        return {};
    auto other = [&](unsigned c) {
        for (unsigned r : charts[c].cone)
            if (r != i && r != j)
                return r;
        throw std::invalid_argument("Invalid fan wall.");
    };
    unsigned k = other(adjacent[0]), l = other(adjacent[1]);
    if (k == l)
        return {}; // duplicated affine patch, only one endpoint
    const auto basis = dual(rays, {i, j, k});
    return {{k, 1}, {l, 1}, {i, -pairing(basis[0], rays[l])}, {j, -pairing(basis[1], rays[l])}};
}

// Extend a local equation to a rational function by its Laurent monomials.
// The difference between its desired order and the minimum character order
// is a torus-invariant representative of the Cartier class. For a curve on
// D_i take the closure from its torus, removing all coordinate factors.
Fan::Degrees Fan::divisor(const Chart &chart, const Support &support, unsigned i, bool strict) const {
    const auto basis = dual(rays, chart.cone);
    Degrees result;
    for (const auto &[j, adjacent] : stars.at(i)) {
        Powers v;
        for (const auto &u : basis)
            v.push_back(pairing(u, rays[j]));
        Z m = pairing(support.at(0), v);
        for (const auto &e : support)
            m = std::min(m, pairing(e, v));
        result[j] = (strict ? minimum.at(j) : Z(0)) - m;
    }
    return result;
}

static Z intersect(const std::map<unsigned, Z> &a, const std::map<unsigned, Z> &b) {
    Z result = 0;
    for (const auto &[r, d] : a)
        if (b.count(r))
            result += d * b.at(r);
    return result;
}

// Adjunction on S: K_S = (S - sum D_v)|S. The reference chart contains
// i, so the coefficient of D_i in the representative of S is zero.
void Fan::finish(V &vertex, const Degrees &degrees, const Chart &chart, unsigned i, const Z &genus) const {
    Z square = 2 * genus - 2 - intersect(divisor(chart, chart.strict, i, true), degrees);
    for (const auto &[j, d] : degrees)
        square += d;
    weights(vertex, genus, square);
}

void Fan::coordinate(V &vertex, unsigned i, unsigned j) const {
    const auto degrees = wall(i, j);
    if (degrees.empty())
        return unweighted(vertex);
    const auto &chart = charts[stars.at(i).at(j).front()];
    finish(vertex, degrees, chart, i, 0);
}

void Fan::section(V &vertex, const std::string &label, const Z &count, const Polynomial *factor) const {
    const auto [index, axis] = labels.at(label);
    const auto &chart = charts[index];
    const unsigned i = chart.cone[axis];
    for (const auto &x : rays[i])
        if (x == 0)
            return unweighted(vertex);
    Support support;
    if (factor) {
        for (const auto &[e, c] : *factor)
            support.push_back(e);
    } else {
        for (const auto &e : chart.strict)
            if (e[axis] == 0)
                support.push_back(e);
    }
    const auto curve = divisor(chart, support, i, false);
    Degrees degrees;
    Z sum = 0, radial = 0;
    for (const auto &[j, b] : curve) {
        const auto relation = wall(i, j);
        if (relation.empty())
            return unweighted(vertex);
        const Z d = intersect(curve, relation);
        if (d % count != 0)
            throw std::logic_error("Inconsistent split toric curve degrees.");
        degrees[j] = d / count;
        sum += degrees[j];
        radial -= degrees[j] * rays[j][0];
    }
    // Adjunction on the smooth toric surface D_i gives the geometric genus.
    // The members of a split section have equal class and disjoint closures.
    const Z degree = intersect(curve, degrees);
    const Z twice = 2 * count + degree - count * sum;
    if (twice % (2 * count) != 0 || radial % rays[i][0] != 0)
        throw std::logic_error("Nonintegral toric curve intersection.");
    degrees[i] = radial / rays[i][0];
    Z genus = twice / (2 * count);
    finish(vertex, degrees, chart, i, genus);
}
} // namespace atlas::surface
