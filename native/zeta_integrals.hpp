// Sum signed rational cone measures. The exact subgroup of attainable
// orders is retained before any scaling of the denominators.
#pragma once
#include "rational_sparse_json.hpp"
#include <algorithm>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace atlas::monodromy::integration {
using sparse_json::Z;
using sparse_json::Q;
using sparse_json::Powers;
using Factors = std::vector<std::pair<Z,Z>>; // (multiplicity, discrepancy)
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
        if (mass != 1) throw std::invalid_argument("The integral fails Z(0) = 1.");
        Json::Value result;
        result["monodromy"] = result["data"] = result["strata"] = Json::arrayValue;
        for (const auto& [g,c] : euler) if (c) {
            if (c.get_den() != 1) throw std::invalid_argument("Nonintegral Milnor character.");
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
} // namespace atlas::monodromy::integration
