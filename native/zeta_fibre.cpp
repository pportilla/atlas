// Integrate a binomial in one coordinate over a resolution of its
// coefficient divisor. The linear forms on the two sides can have
// common factors, and the smooth torus zero may have multiplicity m.
#include "zeta_fibre.hpp"
#include "local_monomial.hpp"
#include "polynomial_pullback.hpp"
#include "rational_sparse_json.hpp"
#include <algorithm>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

namespace atlas::monodromy {
namespace {
using namespace sparse_json;
using Endpoints = std::pair<Z,Z>;
using Weights = std::map<Terms, Endpoints>;

Z integer(const Json::Value& v) { return Z(v.asString(), 10); }

struct Fibre {
    size_t axis;
    Z low, high, m;
    Terms base;
    Weights weights;
    Terms marked;
};

// Preserve the direct binomial charts when a common local unit
// accounts for all additional terms in the two coefficients.
bool common_unit(const Terms& a, const Terms& b) {
    if (a.size() != b.size()) return false;
    const auto& [e,c] = *a.begin();
    const auto& [h,v] = *b.begin();
    auto j = b.begin();
    for (const auto& [i,u] : a) {
        if (u*v != j->second*c) return false;
        for (size_t t = 0; t < e.size(); ++t)
            if (i[t] < e[t] || i[t]-e[t] != j->first[t]-h[t]) return false;
        ++j;
    }
    return true;
}

// Split off coordinate powers before factorization. Only the distinct
// factors meeting the origin are needed in the base equation.
bool collect(Terms f, size_t width, bool high, Weights& weights) {
    auto add = [&](const Terms& factor, const Z& exponent) {
        auto& pair = weights[factor];
        (high ? pair.second : pair.first) += exponent;
    };
    Powers least = f.begin()->first;
    for (const auto& [e,c] : f)
        for (size_t j = 0; j < width; ++j) least[j] = std::min(least[j], e[j]);
    if (local::total_degree(least)) {
        for (size_t j = 0; j < width; ++j) if (least[j]) {
            Powers e(width);
            e[j] = 1;
            add({{e,1}}, least[j]);
        }
        Terms rest;
        for (const auto& [e,c] : f) {
            Powers m = e;
            for (size_t j = 0; j < width; ++j) m[j] -= least[j];
            rest.emplace(std::move(m), c);
        }
        f.swap(rest);
    }
    if (f.count(Powers(width))) return true;
    // This is a speculative acceleration. Leave expensive coefficient
    // factorizations to the ordinary resolution search.
    if (local::max_total_degree(f) > 128 || f.size() > 2048) return false;
    for (const auto& [factor, power] : primary::factors(f, width))
        if (!factor.count(Powers(width))) add(factor, power);
    return true;
}

std::optional<Fibre> coefficient_divisor(const Terms& a, const Terms& b, size_t n,
                                         size_t axis, const Z& u, const Z& v, const Z& m) {
    Fibre fibre{axis,u,v,m,{{Powers(n),1}},{},{}};
    if (!collect(a,n,false,fibre.weights) || !collect(b,n,true,fibre.weights)) return {};
    for (const auto& [factor, pair] : fibre.weights) {
        fibre.base = primary::multiply(fibre.base, factor);
        if (fibre.base.size() > 4096) return {};
    }
    // A reduced resolution may collect disjoint strict transforms
    // under one label. When the two orders distinguish the primes,
    // a single repeated factor asks for a labelled divisor instead.
    if (v != u && !fibre.weights.empty() && std::any_of(fibre.weights.begin(),fibre.weights.end(),
            [&](const auto& pair) { return pair.second != fibre.weights.begin()->second; })) {
        auto least = std::min_element(fibre.weights.begin(),fibre.weights.end(),[](auto& a,auto& b) {
            return a.first.size() < b.first.size();
        });
        fibre.marked = least->first;
        fibre.base = primary::multiply(fibre.base, fibre.marked);
        if (fibre.base.size() > 4096) return {};
    }
    return fibre;
}

// The coefficients c_j of z^(u+jd) come from a binomial to the m-th
// power precisely when c_(j+1)/c_j = (m-j)/(j+1) * c_1/(m c_0).
// Check this in the function field by clearing denominators.
std::optional<Fibre> candidate(const Terms& f, size_t axis, size_t width) {
    std::map<Z, Terms> by_degree;
    for (const auto& [e,c] : f) {
        Powers a = e;
        a.erase(a.begin()+axis);
        by_degree[e[axis]].emplace(std::move(a),c);
    }
    if (by_degree.size() < 2) return {};
    const auto& [u,a] = *by_degree.begin();
    const auto& [v,b] = *by_degree.rbegin();
    const size_t n = width-1;
    if (a.count(Powers(n)) || b.count(Powers(n))) return {};
    const Z m = by_degree.size()-1;
    if (m == 1 && common_unit(a,b)) return {};
    const auto& [t,second] = *std::next(by_degree.begin());
    if (v-u != m*(t-u)) return {};
    Z j = 0;
    for (auto it = by_degree.begin(); it != by_degree.end(); ++it, ++j) {
        if (it->first != u + j*(t-u)) return {};
        if (j == 0 || j == m) continue;
        auto left = primary::multiply(a, std::next(it)->second);
        auto right = primary::multiply(second, it->second);
        for (auto& [e,c] : left) c *= m*(j+1);
        for (auto& [e,c] : right) c *= m-j;
        if (left != right) return {};
    }
    return coefficient_divisor(a,b,n,axis,u,v,m);
}

// Try the product of two summands in the original coordinates if
// separating a high-degree tail substantially reduces the degree
// of the divisor to resolve. No coprimality is assumed. The chart
// verifier must still separate the two orders on the origin fibre.
std::optional<Fibre> degree_split(const Terms& f, size_t width) {
    if (width < 2 || width > 64 || f.size() < 3 || f.size() > 2048) return {};
    std::set<Z> degrees;
    for (const auto& [e,c] : f) degrees.insert(local::total_degree(e));
    if (*degrees.begin() == 0 || degrees.size() < 2) return {};
    Z gap = 0, cut = 0;
    for (auto i = std::next(degrees.begin()); i != degrees.end(); ++i) {
        Z step = *i - *std::prev(i);
        if (step >= gap) { gap = std::move(step); cut = *i; }
    }
    if (gap < cut-gap) return {};
    Terms a, b;
    for (const auto& [e,c] : f) (local::total_degree(e) < cut ? a : b).emplace(e,c);
    auto t = coefficient_divisor(a,b,width,width,0,0,1);
    if (!t || 2*local::max_total_degree(t->base) > *degrees.rbegin()) return {};
    return t;
}

Json::Value candidates(const Terms& f, size_t width) {
    Json::Value result(Json::arrayValue);
    if (width < 2 || width > 64 || f.size() < 3 || f.size() > 2048) return result;
    std::vector<Fibre> fibres;
    if (width >= 3) {
        for (size_t i = 0; i < width; ++i)
            if (auto t = candidate(f,i,width)) fibres.push_back(std::move(*t));
    }
    std::stable_sort(fibres.begin(), fibres.end(), [](const Fibre& a, const Fibre& b) {
        return std::make_tuple(a.base.size(),a.weights.size()) < std::make_tuple(b.base.size(),b.weights.size());
    });
    for (const auto& t : fibres) {
        Json::Value item;
        item["axis"] = Json::UInt64(t.axis);
        item["terms"] = term_list(t.base);
        result.append(std::move(item));
    }
    if (auto t = degree_split(f,width)) {
        Json::Value item;
        item["split"] = "degree";
        item["terms"] = term_list(t->base);
        result.append(std::move(item));
    }
    return result;
}

struct Direction {
    Z nu, a, b;
    Z diff; // (b-a)/m
};

Direction direction(const Z& nu, const Z& a, const Z& b, const Z& m) {
    if (nu <= 0 || a < 0 || b < 0 || (b-a)%m != 0)
        throw std::invalid_argument("Invalid binomial orders.");
    return {nu,a,b,(b-a)/m};
}

using Directions = std::map<std::string, Direction>;
Directions orders(const Fibre& f, const Json::Value& request, size_t n, bool& transverse) {
    const auto& proof = request["base"];
    if (read_terms(proof["terms"],n) != f.base)
        throw std::invalid_argument("The base equation differs from the coefficient divisor.");
    std::map<std::string, Endpoints> expected;
    for (const auto& row : proof["data"]) {
        auto label = row["component"].asString();
        Endpoints value{integer(row["n"]),integer(row["nu"])};
        if (value.first <= 0 || !expected.emplace(label,value).second)
            throw std::invalid_argument("Invalid numerical data in the base.");
    }
    Directions result;
    for (const auto& chart : proof["charts"]) {
        primary::Basis images;
        for (const auto& p : chart["images"]) images.push_back(read_terms(p,n));
        if (images.size() != n) throw std::invalid_argument("A base chart needs its whole map.");
        primary::Basis pulls;
        for (const auto& [factor, weight] : f.weights) {
            pulls.push_back(primary::substitute_all(factor, images, n));
            if (pulls.back().empty()) throw std::invalid_argument("A coefficient vanishes on the chart.");
        }
        primary::Basis moving;
        for (const auto& component : chart["components"]) {
            auto label = component["id"].asString();
            if (!expected.count(label)) continue;
            const auto& [total,nu] = expected.at(label);
            const auto h = read_terms(component["equation"],n);
            if (local::max_total_degree(h) == 0)
                throw std::invalid_argument("A base component needs a divisor equation.");
            Z a = 0, b = 0, seen = 0;
            size_t i = 0;
            for (const auto& [factor, weight] : f.weights) {
                auto p = pulls[i++];
                while (auto q = primary::divides(p,h,n)) {
                    seen += (factor == f.marked ? 2 : 1);
                    if (seen > total) throw std::invalid_argument("Incorrect total coefficient order.");
                    a += weight.first;
                    b += weight.second;
                    p = std::move(*q);
                }
            }
            // Even when h splits, the sum of the lower bounds for the
            // individual orders must reach the certified support order.
            if (seen != total) throw std::invalid_argument("Incomplete factor orders in a base chart.");
            const auto [it, fresh] = result.emplace(label,direction(nu,a,b,f.m));
            if (!fresh && (it->second.a != a || it->second.b != b))
                throw std::invalid_argument("The base charts disagree on a coefficient order.");
            if (a != b) moving.push_back(h);
        }
        // On a punctured fibre axis the fibre variable is a unit.
        // Certify that every point over the base origin still lies
        // on a component where the endpoint orders differ. It suffices
        // that one coordinate be a product of such equations and a unit.
        if (transverse) {
            transverse = std::any_of(images.begin(), images.end(), [&](Terms p) {
                if (p.empty()) return false;
                for (const auto& h : moving)
                    while (auto q = primary::divides(p,h,n)) p = std::move(*q);
                return local::max_total_degree(p) == 0;
            });
        }
    }
    if (result.size() != expected.size())
        throw std::invalid_argument("Missing base component in the coefficient charts.");
    return result;
}

using Factors = std::vector<std::pair<Z,Z>>; // (multiplicity, discrepancy)
using Cone = std::vector<Direction>;
struct Integrals {
    std::map<Factors,Q> terms;
    std::map<Z,Q> euler;
    Q mass = 0;
    Z twist;
    size_t steps = 0;

    // A twist selects exactly the contributions whose lattice of
    // orders is contained in twist*Z. For an exact lattice g*Z,
    // g times the 1/s coefficient at infinity gives the total Euler
    // characteristic of the open divisors of multiplicity g.
    void add(const Z& g, Factors factors, Q weight) {
        if (g <= 0 || factors.empty()) throw std::invalid_argument("Empty order cone over the origin.");
        Q at_zero = weight;
        for (auto& [n,nu] : factors) {
            at_zero /= nu;
            Z d = gcd(n,nu);
            weight /= d;
            n /= d;
            nu /= d;
        }
        mass += at_zero;
        if (factors.size() == 1) euler[g] += weight*g/factors.front().first;
        if (g % twist != 0) return;
        std::sort(factors.begin(),factors.end());
        terms[factors] += weight;
    }

    Json::Value output() const {
        if (mass != 1) throw std::invalid_argument("The binomial integral fails Z(0) = 1.");
        Json::Value result;
        result["monodromy"] = result["data"] = result["strata"] = Json::arrayValue;
        for (const auto& [g,c] : euler) if (c) {
            if (c.get_den() != 1) throw std::invalid_argument("Nonintegral binomial Milnor character.");
            Json::Value pair;
            pair.append(g.get_str());
            pair.append(c.get_num().get_str());
            result["monodromy"].append(std::move(pair));
        }
        size_t id = 0;
        for (const auto& [factors,c] : terms) if (c) {
            Json::Value labels(Json::arrayValue);
            Z scale = c.get_den();
            for (const auto& [n,nu] : factors) {
                Json::Value row;
                std::string label = "A" + std::to_string(++id);
                row["component"] = label;
                row["n"] = Z(scale*n).get_str();
                row["nu"] = Z(scale*nu).get_str();
                row["auxiliary"] = true;
                result["data"].append(std::move(row));
                labels.append(label);
                scale = 1;
            }
            Json::Value stratum;
            stratum.append(std::move(labels));
            stratum.append(c.get_num().get_str());
            result["strata"].append(std::move(stratum));
        }
        return result;
    }
};

// The primitive wall functional is (b-a)/(m*content). Its kernel
// lattice is saturated, and the order on this kernel has content
// given by the two-row minors of (a,primitive functional).
struct Slice {
    Integrals& out;
    Z m, ga = 0, gb = 0, content = 0, wall = 0;

    void run(const Cone& axes, const Z& chi) {
        for (const auto& r : axes) {
            ga = gcd(ga,r.a);
            gb = gcd(gb,r.b);
            content = gcd(content,r.diff);
            mixed |= r.diff < 0;
        }
        if (!content) throw std::invalid_argument("Missing fibre direction.");
        for (size_t i = 0; i < axes.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                wall = gcd(wall,Z(axes[i].a*axes[j].diff-axes[j].a*axes[i].diff));
        wall /= content;
        cut(axes,chi);
    }

    void cut(Cone axes, Z volume) {
        if (++out.steps > 200000) throw std::invalid_argument("Too many binomial integration cones.");
        const size_t n = axes.size();
        size_t pos = n, neg = n, off_wall = 0;
        for (size_t i = 0; i < n; ++i) {
            if (axes[i].diff > 0) pos = i;
            if (axes[i].diff < 0) neg = i;
            if (axes[i].diff != 0) ++off_wall;
        }
        if (pos != n && neg != n) {
            // Split a mixed edge at its intersection with the wall.
            // Retaining the full linear combination is harmless. The
            // same scale appears in both volume and denominator.
            const auto& p = axes[pos];
            const auto& q = axes[neg];
            const Z d = gcd(p.diff,q.diff);
            const Z u = -q.diff/d, v = p.diff/d;
            Direction ray{u*p.nu+v*q.nu,u*p.a+v*q.a,u*p.b+v*q.b,0};
            auto other = axes;
            axes[pos] = ray;
            other[neg] = std::move(ray);
            cut(std::move(axes), u*volume);
            cut(std::move(other), v*volume);
            return;
        }
        Factors whole, face;
        Q weight = volume, boundary = volume;
        for (const auto& r : axes) {
            const Z& order = pos != n ? r.a : r.b;
            if (order) whole.emplace_back(order,r.nu);
            else weight /= r.nu;
            if (r.diff == 0) {
                if (order) face.emplace_back(order,r.nu);
                else boundary /= r.nu;
            }
        }
        out.add(pos != n ? ga : gb, std::move(whole),weight);
        // Count each full wall facet just once from the positive side.
        // Divide the cone volume by the primitive height. The binomial
        // has 'content' distinct roots on the remaining torus, each
        // with strict-transform multiplicity m.
        if (off_wall == 1 && pos != n && wall != 0 && mixed) {
            boundary *= content*content;
            boundary /= axes[pos].diff;
            out.add(wall,face,-boundary);
            face.emplace_back(m,1);
            out.add(gcd(wall,m),std::move(face),boundary);
        }
    }
    bool mixed = false;
};

Json::Value integrate(const Fibre& f, const Json::Value& request, size_t width) {
    const bool split = f.axis == width;
    bool transverse = !split && request["nearby"].asBool();
    auto data = orders(f, request, split ? width : width-1, transverse);
    // With no independent fibre coordinate the order difference
    // must define a nonconstant character on every comparison wall.
    // Check every component, including strata of Euler number zero.
    if (split) {
        for (const auto& [name,r] : data)
            if (!r.diff) throw std::invalid_argument("Equal summand orders on the comparison divisor.");
    }
    Integrals result, nearby;
    nearby.twist = 1;
    result.twist = integer(request["twist"]);
    if (result.twist <= 0) throw std::invalid_argument("A twist must be positive.");
    for (const auto& entry : request["base"]["strata"]) {
        Cone axes;
        for (const auto& name : entry[0]) {
            auto it = data.find(name.asString());
            if (it == data.end()) throw std::invalid_argument("Unknown base component.");
            axes.push_back(it->second);
        }
        if (transverse) Slice{nearby,f.m}.run(axes,integer(entry[1]));
        if (!split) axes.push_back(direction(1,f.low,f.high,f.m));
        Slice{result,f.m}.run(axes,integer(entry[1]));
    }
    auto out = result.output();
    if (transverse) out["transverse"] = nearby.output()["monodromy"];
    out["branches"] = Json::arrayValue;
    auto branch = [&](const std::string& kind, const Z& n, const Terms& factor) {
        if (n <= 1) return;
        Json::Value row;
        row["kind"] = kind;
        row["n"] = n.get_str();
        row["terms"] = term_list(factor);
        out["branches"].append(std::move(row));
    };
    branch("coordinate",f.low,{});
    bool binomial_through_origin = false;
    for (const auto& [factor,pair] : f.weights) {
        branch("coefficient",std::min(pair.first,pair.second),factor);
        // After the common part is removed the lower coefficient
        // vanishes exactly when it has a remaining prime at the origin.
        binomial_through_origin |= pair.first > pair.second;
    }
    if (binomial_through_origin) branch("binomial",f.m,{});
    return out;
}
} // namespace

Json::Value fibre_operation(const Json::Value& request) {
    size_t width = request["width"].asUInt64();
    const Terms f = read_terms(request["terms"],width);
    if (request["operation"] == "zeta_fibres") return candidates(f,width);
    if (request.isMember("split")) {
        if (request["split"] != "degree" || request.isMember("axis"))
            throw std::invalid_argument("Invalid summand split.");
        auto t = degree_split(f,width);
        if (!t) throw std::invalid_argument("The source has no such summand split.");
        return integrate(*t,request,width);
    }
    if (!request["axis"].isUInt64() || request["axis"].asUInt64() >= width)
        throw std::invalid_argument("Invalid binomial fibre coordinate.");
    const auto t = candidate(f,request["axis"].asUInt64(),width);
    if (!t) throw std::invalid_argument("The source has no such binomial factorization.");
    return integrate(*t,request,width);
}
} // namespace atlas::monodromy
