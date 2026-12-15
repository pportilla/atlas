// Integrate on a common refinement of the domains of linearity of
// the Newton orders of the individual factors. Cone indices replace
// regularization. Cayley volumes count all open angular strata.
#include "zeta_fan.hpp"
#include "zeta_integrals.hpp"
#include "primary_decomposition.hpp"
#include "device_rational.hpp"
#include "lattice_volume.hpp"
#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

namespace atlas::monodromy {
namespace {
using namespace sparse_json;
using Face = std::vector<size_t>;
using Rays = std::vector<Powers>;
using Divisor = std::vector<std::pair<Terms,Z>>;
using Mask = size_t;
Mask bit(size_t j) { return Mask(1) << j; }
struct Decline {};

Z dot(const Powers& u, const Powers& v) {
    Z result;
    for (size_t j = 0; j < u.size(); ++j)
        mpz_addmul(result.get_mpz_t(),u[j].get_mpz_t(),v[j].get_mpz_t());
    return result;
}

// Factor after removing coordinate monomials and a diagonal isogeny.
// The latter is étale on the torus. We put the scales back before
// computing either the order lattice or the volumes.
struct Input {
    size_t n;
    Powers low, scale;
    Divisor parts;

    Input(size_t width, Powers orders, Powers steps)
        : n(width), low(std::move(orders)), scale(std::move(steps)) {}

    Input(const Terms& f, size_t width) : n(width), low(f.begin()->first), scale(n) {
        for (const auto& [e,c] : f) for (size_t j = 0; j < n; ++j) {
            low[j] = std::min(low[j],e[j]);
            scale[j] = gcd(scale[j],e[j]-f.begin()->first[j]);
        }
        for (auto& m : scale) if (!m) m = 1;
        Terms reduced;
        for (const auto& [e,c] : f) {
            Powers p(n);
            for (size_t j = 0; j < n; ++j) p[j] = (e[j]-low[j])/scale[j];
            if (std::accumulate(p.begin(),p.end(),Z(0)) > 96) throw Decline{};
            reduced.emplace(std::move(p),c);
        }
        for (const auto& [g,m] : primary::factors(reduced,n)) {
            if (g.count(Powers(n))) continue;
            Terms lifted;
            for (const auto& [e,c] : g) {
                Powers p(e);
                for (size_t j = 0; j < n; ++j) p[j] *= scale[j];
                lifted.emplace(std::move(p),c);
            }
            parts.emplace_back(std::move(lifted),m);
        }
        if (parts.size() < 2 || parts.size() > 12) throw Decline{};
    }
};

// For a new monomial, cut along its equality with the old minimum.
// This difference is linear on every old cone. Subdivide each edge
// across which the difference changes sign, in its whole star. Every
// new ray is on the wall so there are no new crossing edges.
struct Fan {
    size_t n;
    Rays rays;
    std::vector<Face> cells;
    size_t work = 0;

    explicit Fan(const Input& input) : n(input.n), rays(n,Powers(n)), cells(1,Face(n)) {
        for (size_t i = 0; i < n; ++i) {
            rays[i][i] = 1;
            cells[0][i] = i;
        }
        for (const auto& [g,m] : input.parts) {
            Rays preceding;
            for (const auto& [e,c] : g) {
                if (!preceding.empty()) cut(preceding,e);
                preceding.push_back(e);
            }
        }
    }

    void cut(const Rays& old, const Powers& e) {
        Powers diff;
        for (const auto& r : rays) {
            Z least = dot(r,old.front());
            for (size_t j = 1; j < old.size(); ++j) least = std::min(least,dot(r,old[j]));
            diff.push_back(dot(r,e)-least);
        }
        std::map<std::pair<size_t,size_t>,size_t> crossing;
        const size_t count = cells.size();
        for (size_t i = 0; i < count; ++i) split(i,diff,crossing);
    }

    void split(size_t i, const Powers& diff,
               std::map<std::pair<size_t,size_t>,size_t>& crossing) {
        if (++work > 80000) throw Decline{};
        // Use the least crossing edge in every simplex so restrictions
        // to common subfaces agree.
        auto a = diff.size(), b = diff.size();
        for (auto j : cells[i]) if (j < diff.size()) {
            if (diff[j] < 0) a = std::min(a,j);
            if (diff[j] > 0) b = std::min(b,j);
        }
        if (a == diff.size() || b == diff.size()) return;
        auto [pos,fresh] = crossing.try_emplace({a,b},rays.size());
        if (fresh) {
            Powers r(n);
            Z d;
            for (size_t j = 0; j < n; ++j) {
                r[j] = diff[b]*rays[a][j]-diff[a]*rays[b][j];
                d = gcd(d,r[j]);
            }
            for (auto& v : r) v /= d;
            rays.push_back(std::move(r));
        }
        if (cells.size() >= 8192) throw Decline{};
        const auto next = cells.size();
        cells.push_back(cells[i]);
        std::replace(cells[i].begin(),cells[i].end(),a,pos->second);
        std::replace(cells[next].begin(),cells[next].end(),b,pos->second);
        split(i,diff,crossing);
        split(next,diff,crossing);
    }

    std::set<Face> positive_faces() const {
        std::set<Face> result;
        if (cells.size()*bit(n) > 250000) throw Decline{};
        std::vector<Mask> occupied(rays.size());
        for (size_t i = 0; i < rays.size(); ++i)
            for (size_t j = 0; j < n; ++j) if (rays[i][j]) occupied[i] |= bit(j);
        for (const auto& cell : cells) for (Mask s = 1; s < bit(n); ++s) {
            Mask used = 0;
            Face face;
            for (size_t j = 0; j < n; ++j) if (s & bit(j)) {
                used |= occupied[cell[j]];
                face.push_back(cell[j]);
            }
            if (used != bit(n)-1) continue;
            std::sort(face.begin(),face.end());
            result.insert(std::move(face));
        }
        return result;
    }
};

struct IntegerMatrix {
    fmpz_mat_t value;
    IntegerMatrix(size_t rows, size_t columns) { fmpz_mat_init(value,rows,columns); }
    ~IntegerMatrix() { fmpz_mat_clear(value); }
    IntegerMatrix(const IntegerMatrix&) = delete;
    void put(size_t i, size_t j, const Z& v) {
        fmpz_set_mpz(fmpz_mat_entry(value,i,j),v.get_mpz_t());
    }
    Z determinant() const {
        fmpz_t d;
        fmpz_init(d);
        rational::det(d,value);
        Z result;
        fmpz_get_mpz(result.get_mpz_t(),d);
        fmpz_clear(d);
        return abs(result);
    }
};

// Write the wedge of the primitive rays as index times a primitive
// exterior vector. Contracting it with the order covector gives a
// vector of content index*order. This tests the saturated lattice,
// even when all displayed rays give orders divisible by a larger number.
struct Lattice {
    Z index, order, projection;
    Face coordinates;
    integration::Factors factors;
    Q scale = 1;

    Lattice(const Rays& rays, const Face& face, const Powers& exponent) {
        const auto n = exponent.size(), d = face.size();
        Powers values;
        for (auto k : face) {
            Z m = dot(rays[k],exponent);
            Z nu = std::accumulate(rays[k].begin(),rays[k].end(),Z(0));
            values.push_back(m);
            if (m) factors.emplace_back(m,nu);
            else scale /= nu;
        }
        IntegerMatrix square(d,d);
        for (Mask s = 0; s < bit(n); ++s) {
            const size_t count = __builtin_popcountll(s);
            if (count != d && count+1 != d) continue;
            for (size_t i = 0; i < d; ++i) {
                size_t k = 0;
                for (size_t j = 0; j < n; ++j)
                    if (s & bit(j)) square.put(i,k++,rays[face[i]][j]);
                if (count != d) square.put(i,k,values[i]);
            }
            Z minor = square.determinant();
            if (!minor) continue;
            if (count == d) {
                if (!projection) {
                    projection = minor;
                    for (size_t j = 0; j < n; ++j) if (!(s & bit(j))) coordinates.push_back(j);
                }
                index = gcd(index,minor);
            } else order = gcd(order,minor);
        }
        if (!index || !order || order%index != 0)
            throw std::logic_error("Invalid cone order lattice.");
        order /= index;
        projection /= index;
        scale *= index;
    }
};

// Use the Cayley polynomial sum u_i*g_i. Its torus singularities are
// exactly dependencies of the logarithmic gradients with all coefficients
// nonzero. We test every nonempty subset, so zero coefficients are covered.
bool transverse(const Divisor& angular, const Powers& scale, const Face& chosen) {
    const auto n = scale.size(), r = chosen.size();
    size_t terms = 0;
    for (auto j : chosen) terms += angular[j].first.size();
    IntegerMatrix exponents(terms,n+r);
    size_t row = 0;
    for (size_t i = 0; i < r; ++i)
        for (const auto& [e,c] : angular[chosen[i]].first) {
            for (size_t j = 0; j < n; ++j) exponents.put(row,j,e[j]);
            exponents.put(row++,n+i,1);
        }
    if (terms <= n+r && size_t(rational::rank(exponents.value)) == terms) return true;
    const auto width = n+r; // u_last = 1, plus the inverse of the coordinate product
    primary::Basis equations(n+r);
    for (size_t i = 0; i < r; ++i) {
        const auto& g = angular[chosen[i]].first;
        const auto& base = g.begin()->first;
        for (const auto& [e,c] : g) {
            Powers p(width);
            for (size_t j = 0; j < n; ++j) p[j] = e[j]/scale[j];
            if (i+1 < r) p[n+i] = 1;
            equations[n+i][p] = c;
            for (size_t j = 0; j < n; ++j) if (e[j] != base[j])
                equations[j][p] = c*(e[j]-base[j]);
        }
    }
    primary::Basis normalized;
    for (const auto& eq : equations) {
        if (eq.empty()) continue;
        if (eq.size() == 1) return true;
        Powers low = eq.begin()->first;
        for (const auto& [e,c] : eq)
            for (size_t i = 0; i < width; ++i) low[i] = std::min(low[i],e[i]);
        auto& next = normalized.emplace_back();
        for (const auto& [e,c] : eq) {
            Powers p(e);
            for (size_t i = 0; i < width; ++i) p[i] -= low[i];
            next.emplace(std::move(p),c);
        }
    }
    normalized.push_back({{Powers(width,1),1},{Powers(width),-1}});
    primary::CertificateBudget budget(100000);
    const auto basis = primary::reduced(normalized,width,false);
    return basis.size() == 1 && basis.front().size() == 1 && basis.front().count(Powers(width));
}

Z cayley(const Divisor& angular, const Lattice& lattice, const Face& chosen) {
    const auto k = lattice.coordinates.size();
    if (chosen.empty()) return k ? 0 : 1;
    const size_t d = k+chosen.size()-1;
    Rays points;
    for (size_t i = 0; i < chosen.size(); ++i)
        for (const auto& [e,c] : angular[chosen[i]].first) {
            Powers p;
            for (auto j : lattice.coordinates) p.push_back(e[j]);
            p.resize(d);
            if (i+1 < chosen.size()) p[k+i] = 1;
            points.push_back(std::move(p));
        }
    auto v = lattice_volume(points,d);
    if (v%lattice.projection != 0) throw std::logic_error("Nonintegral angular volume.");
    v /= lattice.projection;
    return k%2 ? -v : v;
}

// For a set S of factors, chi(all in S nonzero) equals (-1)^k
// times their Cayley volume. Over a point with at least one zero,
// the Cayley complement has a free torus factor or is empty.
// Invert the Boolean sums to get the exact set of vanishing factors.
struct Stratum {
    Z chi, extra_order;
    integration::Factors extra;
};
using Strata = std::vector<Stratum>;
Strata open_strata(const Divisor& angular, const Powers& scale, const Lattice& lattice) {
    const auto r = angular.size();
    if (r > 9) throw Decline{};
    const auto all = bit(r)-1;
    Powers chi(all+1);
    for (Mask s = 0; s <= all; ++s) {
        Face chosen;
        for (size_t j = 0; j < r; ++j) if (s & bit(j)) chosen.push_back(j);
        if (s && !transverse(angular,scale,chosen)) throw Decline{};
        chi[all-s] = cayley(angular,lattice,chosen);
    }
    for (size_t j = 0; j < r; ++j) for (Mask s = 0; s <= all; ++s)
        if (s & bit(j)) chi[s] -= chi[s-bit(j)];
    Strata result;
    for (Mask s = 0; s <= all; ++s) if (chi[s]) {
        Stratum row{chi[s],0,{}};
        for (size_t j = 0; j < r; ++j) if (s & bit(j)) {
            const auto& m = angular[j].second;
            row.extra_order = gcd(row.extra_order,m);
            row.extra.emplace_back(m,1);
        }
        result.push_back(std::move(row));
    }
    return result;
}

Json::Value integrate(const Input& input, const Z& twist) {
    Fan fan(input);
    integration::Integrals out;
    out.twist = twist;
    const auto n = input.n;
    std::map<std::pair<Divisor,size_t>,Strata> cache;
    for (const auto& face : fan.positive_faces()) {
        Powers w(n);
        for (auto k : face) for (size_t j = 0; j < n; ++j) w[j] += fan.rays[k][j];
        Powers exponent(input.low);
        Divisor angular;
        for (const auto& [g,m] : input.parts) {
            Terms initial;
            Z least;
            for (const auto& [e,c] : g) {
                Z value = dot(w,e);
                if (initial.empty() || value < least) {
                    least = value;
                    initial.clear();
                }
                if (value == least) initial.emplace(e,c);
            }
            const auto& base = initial.begin()->first;
            for (size_t j = 0; j < n; ++j) exponent[j] += m*base[j];
            if (initial.size() > 1) angular.emplace_back(std::move(initial),m);
        }
        if (angular.empty() && face.size() < n) continue;
        Lattice lattice(fan.rays,face,exponent);
        auto [it,fresh] = cache.try_emplace({angular,face.size()});
        if (fresh) it->second = open_strata(angular,input.scale,lattice);
        for (const auto& row : it->second) {
            auto factors = lattice.factors;
            factors.insert(factors.end(),row.extra.begin(),row.extra.end());
            out.add(gcd(lattice.order,row.extra_order),std::move(factors),lattice.scale*row.chi);
        }
    }
    auto result = out.output();
    auto& proof = result["certificate"];
    proof["coordinate_orders"] = strings(input.low);
    for (const auto& [g,m] : input.parts) {
        Json::Value part;
        part["terms"] = term_list(g);
        part["multiplicity"] = m.get_str();
        proof["factors"].append(std::move(part));
    }
    proof["rays"] = Json::UInt64(fan.rays.size());
    proof["cones"] = Json::UInt64(fan.cells.size());
    return result;
}
// Specialize the parameters of a coordinate stratum to one. If every
// projected support survives and every compact face stays transverse,
// the same relative toric resolution works on a dense parameter open.
void nearby(const Input& input, Json::Value& result) {
    auto& rows = result["nearby"];
    rows = Json::arrayValue;
    auto branch = [&](const Z& m, const Terms& g) {
        Json::Value row;
        row["model"] = "smooth component";
        row["equation"] = term_list(g);
        row["multiplicity"] = m.get_str();
        Json::Value term;
        term.append(m.get_str());
        term.append("1");
        row["monodromy"].append(std::move(term));
        rows.append(std::move(row));
    };
    for (size_t j = 0; j < input.n; ++j) if (input.low[j]) {
        Powers e(input.n);
        e[j] = 1;
        branch(input.low[j],{{e,1}});
    }
    for (const auto& [g,m] : input.parts) branch(m,g);
    for (Mask s = 1; s+1 < bit(input.n); ++s) {
        const size_t k = __builtin_popcountll(s);
        if (k == 1 || (input.n > 5 && k+1 < input.n)) continue;
        auto project = [&](const Powers& p) {
            Powers q;
            for (size_t j = 0; j < input.n; ++j) if (s & bit(j)) q.push_back(p[j]);
            return q;
        };
        Input slice(k,project(input.low),project(input.scale));
        bool valid = true;
        for (const auto& [g,m] : input.parts) {
            Terms restricted;
            for (const auto& [e,c] : g) restricted[project(e)] += c;
            if (restricted.count(Powers(k))) continue; // a unit at a generic parameter
            for (const auto& [e,c] : restricted) if (!c) valid = false;
            slice.parts.emplace_back(std::move(restricted),m);
        }
        if (!valid || (slice.parts.empty() && slice.low == Powers(k))) continue;
        Json::Value row;
        row["model"] = "transverse Newton factors";
        for (size_t j = 0; j < input.n; ++j) if (s & bit(j)) row["axes"].append(Json::UInt64(j));
        try {
            row["monodromy"] = integrate(slice,1)["monodromy"];
        } catch (const Decline&) {
            continue;
        } catch (const std::runtime_error&) {
            // Optional slice exceeded a certificate budget.
            continue;
        }
        rows.append(std::move(row));
    }
}
} // namespace

Json::Value fan_operation(const Json::Value& request) {
    const size_t n = request["width"].asUInt64();
    if (n < 2 || n > 8) return {};
    auto f = read_terms(request["terms"],n);
    if (f.size() < 3 || f.size() > 192 || f.count(Powers(n))) return {};
    Z twist(request["twist"].asString(),10);
    if (twist <= 0) throw std::invalid_argument("A twist must be positive.");
    try {
        Input input(f,n);
        auto result = integrate(input,twist);
        if (request["nearby"].asBool()) nearby(input,result);
        return result;
    } catch (const Decline&) {
        return {};
    }
}
} // namespace atlas::monodromy
