// Integrate a sum of powers and a mixed term over a resolved coefficient.
// Each stratum contributes on the minimum faces of one simplex. Both the
// torus covering degree and the lattice of orders use integer arithmetic.
#pragma once
#include "power_fibre.hpp"
#include "zeta_integrals.hpp"

namespace atlas::monodromy::integration {
class PowerIntegral {
    using Model = power_fibre::Model;
    using Mask = size_t;
    static Mask bit(size_t j) { return Mask(1) << j; }
    struct Face {
        Mask mask;
        size_t count = 0;
        Z cover = 1, period = 1, complement = 0, height;
    };

    const Model& model;
    const size_t n;
    Z product = 1;
    Linear common{1,0};
    std::vector<Linear> free_ray, ray;
    std::vector<Face> faces;
    std::map<Z,Z> outer;
    Integrals out;

    // On the outer tie J the common minimum r generates period*Z.
    // The mixed term adds one character of content delta on its kernel.
    // Here d is the gcd of the multiplicities of the coefficient stratum.
    static std::pair<Z,Z> mixed(const Face& face, const Z& d) {
        Z content = gcd(face.complement,d);
        Z delta = gcd(content,face.height);
        return {face.cover*delta, face.period*(content/delta)};
    }

    static Angular angular(size_t count, const Z& cover) {
        if (count == 1) return {1,0,0};
        return {0,count%2 ? -cover : cover,0};
    }

    void denominators(const Face& face, const Factors& base, bool shifted,
                      Factors& factors, Q& weight) const {
        for (size_t i = 0; i < n; ++i) if (!(face.mask & bit(i)))
            (shifted ? ray[i] : free_ray[i]).append(factors,weight);
        for (const auto& [order,nu] : base) {
            if (!shifted) weight /= nu;
            else {
                Q a = Q(order)/model.gap;
                Linear{a,nu+a*common.constant}.append(factors,weight);
            }
        }
    }

public:
    using Character = std::map<Z,Z>;
    PowerIntegral(const Model& m, const Z& twist) : model(m), n(m.powers.size()) {
        if (n > 12) throw std::invalid_argument("Too many faces in the power fibre.");
        if (twist <= 0) throw std::invalid_argument("A twist must be positive.");
        out.twist = twist;
        for (const auto& k : m.powers) {
            product *= k;
            Q scale = Q(1)/k;
            common.constant += scale;
            free_ray.push_back({0,scale});
        }
        for (size_t i = 0; i < n; ++i) {
            Q a = Q(m.mixed[i])/m.powers[i]/m.gap;
            ray.push_back({a,free_ray[i].constant+a*common.constant});
        }
        for (Mask J = 0; J < bit(n); ++J) {
            Face face{};
            face.mask = J;
            Q height = 1;
            for (size_t i = 0; i < n; ++i) {
                if (J & bit(i)) {
                    ++face.count;
                    face.cover *= m.powers[i];
                    face.period = lcm(face.period,m.powers[i]);
                    height -= Q(m.mixed[i])/m.powers[i];
                } else face.complement = gcd(face.complement,m.mixed[i]);
            }
            height *= face.period;
            if (height.get_den() != 1) throw std::logic_error("Nonintegral tie character.");
            face.height = height.get_num();
            face.cover /= face.period;
            if (J) outer[face.period] += face.count%2 ? face.cover : -face.cover;
            faces.push_back(std::move(face));
        }
    }

    void add(const Factors& base, const Z& chi) {
        if (!chi) return;
        Z d = 0;
        for (const auto& [order,nu] : base) d = gcd(d,order);
        for (const auto& face : faces) {
            // A unit coefficient admits no positive tie of all vertices.
            if (!d && face.count == n) continue;
            if (face.mask) {
                // For the outer minimum integrate r up to the mixed tie.
                // Write the finite interval as two half-lines.
                for (bool shifted : {false,true}) {
                    Factors factors;
                    Q weight = Q(chi)*face.cover/product;
                    if (shifted) weight = -weight;
                    common.append(factors,weight);
                    denominators(face,base,shifted,factors,weight);
                    angular(face.count,face.cover).add(out,face.period,std::move(factors),weight);
                }
            }
            auto [cover,order] = mixed(face,d);
            Factors factors;
            Q weight = Q(chi)*cover/product/model.gap;
            denominators(face,base,true,factors,weight);
            angular(face.count+1,cover).add(out,order,std::move(factors),weight);
        }
    }

    // Only the all-vertex tie on a singleton base stratum adds a term
    // of order 1/s to the outer contribution at infinity. This transports
    // A'Campo witnesses from any other zero of the coefficient as well.
    Character transport(const Character& base) const {
        auto result = outer;
        for (const auto& [d,chi] : base) if (chi) {
            auto [cover,order] = mixed(faces.back(),d);
            result[order] += chi*cover*(n%2 ? -1 : 1);
        }
        return result;
    }

    Json::Value output(const Character& base) const {
        auto check = transport(base);
        for (const auto& [order,value] : out.euler) check[order] -= value;
        for (const auto& [order,value] : check)
            if (value) throw std::logic_error("Inconsistent power fibre character.");
        return out.output();
    }
    Json::Value unit_character() const {
        PowerIntegral unit(model,1);
        unit.add({},1);
        return unit.out.output()["monodromy"];
    }
};
} // namespace atlas::monodromy::integration
