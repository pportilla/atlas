// Local zeta functions for a sum of powers and a monomial times a
// homogeneous form, with a second homogeneous form on the same block.
// Keep the projective directions of that block. Ordinary double points
// of the angular equation give a second, independent cone integral.
#include "zeta_pencil.hpp"
#include "zeta_integrals.hpp"
#include "primary_decomposition.hpp"
#include "local_monomial.hpp"
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace atlas::monodromy {
namespace {
using namespace sparse_json;
using integration::Factors;
using integration::Integrals;
using primary::Basis;
using Axes = std::vector<size_t>;
using Mask = size_t;
Mask bit(size_t j) { return Mask(1) << j; }

struct Pencil {
    Axes base, block;
    // The final entries refer to the radial coordinate of the block.
    Powers powers, mixed;
    Terms low, high;
    Q gap = 1;
    Z nodes = 0;
};

// On this partition require exactly sum a_i x_i^m_i + x^lambda P(z) + Q(z).
// The mixed exponent must be strictly inside the coordinate simplex.
std::optional<Pencil> candidate(const Terms& f, size_t width, Mask base) {
    Pencil p;
    for (size_t j = 0; j < width; ++j)
        (base & bit(j) ? p.base : p.block).push_back(j);
    const auto l = p.base.size();
    if (!l || p.block.size() < 2) return {};
    p.powers.assign(l+1, 0);
    for (const auto& [e,c] : f) {
        Powers outer, inner;
        for (auto i : p.base) outer.push_back(e[i]);
        for (auto i : p.block) inner.push_back(e[i]);
        Z degree = local::total_degree(inner);
        if (!degree) {
            size_t axis = l;
            for (size_t i = 0; i < l; ++i) if (outer[i]) {
                if (axis != l || outer[i] < 2 || p.powers[i]) return {};
                axis = i;
            }
            if (axis == l) return {};
            p.powers[axis] = outer[axis];
        } else if (!local::total_degree(outer)) {
            if (degree > 32 || (p.powers[l] && degree != p.powers[l])) return {};
            p.powers[l] = degree;
            p.high.emplace(std::move(inner), c);
        } else {
            outer.push_back(degree);
            if (p.mixed.empty()) p.mixed = outer;
            if (p.mixed != outer) return {};
            p.low.emplace(std::move(inner), c);
        }
    }
    if (p.low.empty() || p.high.empty()) return {};
    for (size_t i = 0; i <= l; ++i) {
        if (p.mixed[i] <= 0 || p.mixed[i] >= p.powers[i]) return {};
        p.gap -= Q(p.mixed[i])/p.powers[i];
    }
    if (p.gap <= 0) return {};
    return p;
}

bool unit(const Basis& gb, size_t n) {
    return gb.size() == 1 && gb[0].size() == 1 && gb[0].count(Powers(n));
}

// In a finite quotient every divisor of a standard monomial is standard.
// Enumerating in increasing variable order visits each exactly once.
std::optional<Z> length(const Basis& gb, size_t n) {
    if (unit(gb,n)) return Z(0);
    if (primary::dimension_lex(gb,n) != 0) return {};
    std::vector<Powers> heads;
    for (const auto& f : gb) heads.push_back(local::global_head(f,true));
    std::vector<std::pair<Powers,size_t>> pending{{Powers(n),0}};
    size_t count = 0;
    while (!pending.empty()) {
        auto [term,first] = std::move(pending.back());
        pending.pop_back();
        if (++count > 4096) return {};
        for (size_t i = first; i < n; ++i) {
            ++term[i];
            if (std::none_of(heads.begin(),heads.end(),[&](const Powers& a) {
                    return local::monomial_divides(a,term);
                })) pending.emplace_back(term,i);
            --term[i];
        }
    }
    return Z(count);
}

// Return the value and the b-1 derivatives in the chart z_p=1.
// The last variable is reserved for the pencil parameter.
Basis chart(const Terms& f, size_t b, size_t pivot) {
    Basis result(b);
    for (const auto& [e,c] : f) {
        Powers m = e;
        m.erase(m.begin()+pivot);
        m.push_back(0);
        result[0][m] = c;
        for (size_t j = 0; j < b-1; ++j) if (m[j]) {
            auto a = m;
            --a[j];
            result[j+1][a] = c*m[j];
        }
    }
    return result;
}

bool certify(Pencil& p) {
    primary::CertificateBudget budget(900000);
    const size_t b = p.block.size();
    for (size_t pivot = 0; pivot < b; ++pivot) {
        auto low = chart(p.low,b,pivot), high = chart(p.high,b,pivot);
        if (!unit(primary::reduced(low,b,false),b) ||
            !unit(primary::reduced(high,b,false),b)) return false;
        // The critical zero scheme of Q + a P is defined by P, Q
        // and the angular derivatives. Smoothness of both individual
        // forms forces a != 0. Reduced isolated points have invertible
        // Hessian since the equation itself has zero differential.
        Basis equations{low[0],high[0]};
        for (size_t i = 1; i < b; ++i) {
            auto row = std::move(high[i]);
            for (const auto& [e,c] : low[i]) {
                auto a = e;
                ++a.back();
                row.emplace(std::move(a),c);
            }
            equations.push_back(std::move(row));
        }
        auto gb = primary::reduced(equations,b,true);
        if (unit(gb,b)) continue;
        if (!length(gb,b) || primary::radical_lex(gb,b) != gb) return false;
        // Count on disjoint first-nonzero charts only after the
        // reducedness test on the full affine chart.
        for (size_t i = 0; i < pivot; ++i) {
            Powers a(b);
            a[i] = 1;
            gb.push_back({{a,1}});
        }
        auto count = length(primary::reduced(gb,b,true),b);
        if (!count) return false;
        p.nodes += *count;
    }
    return true;
}

// Euler number of a smooth complete intersection in P^(b-1).
Z smooth_euler(size_t b, const Powers& degrees) {
    Powers v(b);
    for (size_t j = 0; j < b; ++j) mpz_bin_uiui(v[j].get_mpz_t(),b,j);
    for (const auto& d : degrees) {
        for (size_t j = b-1; j > 0; --j) v[j] = d*v[j-1];
        v[0] = 0;
        for (size_t j = 1; j < b; ++j) v[j] -= d*v[j-1];
    }
    return v.back();
}

// Content of a list of independent characters on a torus, followed
// by the period of one order function on their common direction space.
// Each Bezout change is integral unimodular. A character of content c
// contributes c to the covering degree. Its primitive coordinate then
// drops out of all the remaining characters.
struct Period {
    Z cover = 1, order;
};
Period periods(std::vector<Powers> rows, const Powers& order) {
    Period out;
    rows.push_back(order);
    for (size_t i = 0; i < rows.size(); ++i) {
        auto& a = rows[i];
        for (size_t j = i+1; j < a.size(); ++j) if (a[j]) {
            Z u,v,g;
            mpz_gcdext(g.get_mpz_t(),u.get_mpz_t(),v.get_mpz_t(),
                       a[i].get_mpz_t(),a[j].get_mpz_t());
            const Z x = a[i]/g, y = a[j]/g;
            for (size_t r = i+1; r < rows.size(); ++r) {
                auto& b = rows[r];
                Z t = u*b[i]+v*b[j];
                b[j] = x*b[j]-y*b[i];
                b[i] = std::move(t);
            }
            a[i] = std::move(g);
            a[j] = 0;
        }
        if (!a[i]) throw std::logic_error("Dependent pencil characters.");
        if (i+1 == rows.size()) out.order = abs(a[i]);
        else out.cover *= abs(a[i]);
    }
    return out;
}

Powers difference(Powers a, const Powers& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] -= b[i];
    return a;
}
Period face_periods(const std::vector<Powers>& vertices, Mask selected,
                    std::vector<Powers> rows = {}) {
    const Powers* first = nullptr;
    for (size_t i = 0; i < vertices.size(); ++i) if (selected & bit(i)) {
        if (first) rows.push_back(difference(vertices[i],*first));
        else first = &vertices[i];
    }
    return periods(std::move(rows),*first);
}

struct Linear {
    Q slope, constant;
    void append(Factors& factors, Q& weight) const {
        if (constant <= 0 || slope < 0) throw std::logic_error("Invalid cone weight.");
        if (!slope) { weight /= constant; return; }
        Z den = lcm(slope.get_den(),constant.get_den());
        factors.emplace_back(slope.get_num()*(den/slope.get_den()),
                             constant.get_num()*(den/constant.get_den()));
        weight *= den;
    }
};

struct Angular {
    Z total, zeros, singular;
    void add(Integrals& out, const Z& order, Factors factors, const Q& weight) const {
        if (total != zeros) out.add(order,factors,weight*(total-zeros));
        if (zeros != singular) {
            factors.emplace_back(1,1);
            out.add(1,std::move(factors),weight*(zeros-singular));
        }
    }
};

struct Integral {
    const Pencil& p;
    const size_t n, b;
    Z low, high, both, product = 1;
    Linear common{1,0};
    std::vector<Linear> free_ray, ray;
    std::vector<Powers> vertices;
    Integrals out;

    Integral(const Pencil& p, const Z& twist)
        : p(p), n(p.powers.size()), b(p.block.size()) {
        out.twist = twist;
        low = smooth_euler(b,{p.mixed.back()});
        high = smooth_euler(b,{p.powers.back()});
        both = smooth_euler(b,{p.mixed.back(),p.powers.back()});
        // Each node changes the Euler number of the complete
        // intersection by (-1)^(b-2). For b=2 count common roots.
        both += (b%2 ? -p.nodes : p.nodes);
        for (size_t i = 0; i < n; ++i) {
            product *= p.powers[i];
            Q h = Q(i+1 == n ? b : 1)/p.powers[i];
            free_ray.push_back({0,h});
            common.constant += h;
            Powers vertex(n);
            vertex[i] = p.powers[i];
            vertices.push_back(std::move(vertex));
        }
        vertices.push_back(p.mixed);
        for (size_t i = 0; i < n; ++i) {
            Q a = Q(p.mixed[i])/p.powers[i]/p.gap;
            ray.push_back({a,free_ray[i].constant+a*common.constant});
        }
    }

    // The orbit is a finite cover of a torus of monomial ratios.
    // A vanished coefficient gives a free torus factor unless
    // there is only one term. Otherwise use the Euler number of
    // a hyperplane in the torus.
    Angular angular(Mask J, const Z& degree) const {
        bool a = J & bit(n), c = J & bit(n-1);
        int k = __builtin_popcountll(J);
        if (k == 1) return {Z(b),a ? low : (c ? high : Z(0)),0};
        Z open = b;
        if (a) open -= low;
        if (c) open -= high;
        if (a && c) open += both;
        if (k%2) open = -open;
        Z critical = 0;
        if (a && c && k == 2) critical = degree*p.nodes;
        return {0,degree*open,critical};
    }

    void faces() {
        // Outer coordinates are q_i=m_i v_i, with v_n the radial
        // order. If precisely the outer entries J minimize at r,
        // set q_i=r+p_i for the others. Subtract the cone where
        // the mixed term wins. At equality substitute r directly.
        for (Mask J = 0; J < bit(n)-1; ++J) {
            if (J) {
                auto h = face_periods(vertices,J);
                auto a = angular(J,h.cover);
                for (bool subtract : {false,true}) {
                    Factors factors;
                    Q weight = Q(h.cover)/product;
                    if (subtract) weight = -weight;
                    common.append(factors,weight);
                    for (size_t i = 0; i < n; ++i) if (!(J & bit(i)))
                        (subtract ? ray[i] : free_ray[i]).append(factors,weight);
                    a.add(out,h.order,std::move(factors),weight);
                }
            }
            Mask K = J | bit(n);
            auto h = face_periods(vertices,K);
            Factors factors;
            Q weight = Q(h.cover)/product/p.gap;
            for (size_t i = 0; i < n; ++i) if (!(J & bit(i)))
                ray[i].append(factors,weight);
            angular(K,h.cover).add(out,h.order,std::move(factors),weight);
        }
    }

    void nodes() {
        if (!p.nodes) return;
        // On the tie x^lambda t^d ~ t^e the two coefficients give
        // Q+aP. Its singular zeros split into ordinary quadratic
        // forms in b variables. The omitted pure powers have orders
        // p_i=q_i-q_n independent on the tie. Their coefficients
        // are units and can be removed simultaneously by torus scaling.
        const size_t l = n-1, width = n+b;
        const Powers tie = difference(vertices[n],vertices[l]);
        Powers wall = tie;
        wall.resize(width);
        Z sheets = 0;
        for (const auto& a : tie) sheets = gcd(sheets,a);
        std::vector<Powers> terms;
        std::vector<Linear> weights;
        Linear diagonal{1,0};
        for (size_t j = 0; j < l+b; ++j) {
            Powers term = vertices[std::min(j,l)];
            term.resize(width);
            if (j >= l) term[j+1] = 2;
            terms.push_back(std::move(term));
            const Linear value = j < l ? ray[j] : Linear{0,Q(1,2)};
            diagonal.slope += value.slope;
            diagonal.constant += value.constant;
            weights.push_back(value);
        }
        // Split the positive p_i and the b doubled quadratic orders
        // at their common minimum. The lattice index already includes
        // the first tie. Divide it out for the second torus cover only.
        for (Mask J = 1; J < bit(l+b); ++J) {
            auto h = face_periods(terms,J,{wall});
            int k = __builtin_popcountll(J);
            Z zero = h.cover/sheets;
            if (k == 1) zero = 0;
            else if (k%2) zero = -zero;
            Q weight = Q(p.nodes*sheets*h.cover)/product/p.gap/bit(b);
            Factors factors;
            diagonal.append(factors,weight);
            for (size_t i = 0; i < l+b; ++i) if (!(J & bit(i)))
                weights[i].append(factors,weight);
            Angular{k == 1 ? 1 : 0,zero,0}.add(out,h.order,std::move(factors),weight);
        }
    }

    Json::Value compute() {
        faces();
        nodes();
        auto result = out.output();
        auto& proof = result["certificate"];
        for (auto i : p.base) proof["power_axes"].append(Json::UInt64(i));
        for (auto i : p.block) proof["projective_axes"].append(Json::UInt64(i));
        proof["lower_degree"] = p.mixed.back().get_str();
        proof["upper_degree"] = p.powers.back().get_str();
        proof["angular_nodes"] = p.nodes.get_str();
        return result;
    }
};
} // namespace

Json::Value pencil_operation(const Json::Value& request) {
    size_t width = request["width"].asUInt64();
    if (width < 3 || width > 8) return {};
    auto f = read_terms(request["terms"],width);
    if (f.size() < 3 || f.size() > 256) return {};
    Z twist(request["twist"].asString(),10);
    if (twist <= 0) throw std::invalid_argument("A twist must be positive.");
    for (Mask axes = 1; axes < bit(width); ++axes) {
        auto pencil = candidate(f,width,axes);
        if (!pencil || !certify(*pencil)) continue;
        return Integral(*pencil,twist).compute();
    }
    return {};
}
} // namespace atlas::monodromy
