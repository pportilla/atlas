#pragma once

#include "local_basis.hpp"
#include <json/json.h>
#include <array>

// Intersection theory on the smooth strict surface of a verified regular fan.
namespace atlas::surface {
using Support = std::vector<local::Powers>;
using Z = mpz_class;
using V = Json::Value;

void unweighted(V &vertex);
void weights(V &vertex, const Z &genus, const Z &square);

class Fan {
    using Cone = std::array<unsigned, 3>;
    struct Chart {
        Cone cone;
        Support strict;
    };
    using Degrees = std::map<unsigned, Z>;
    std::vector<local::Powers> rays;
    std::vector<Chart> charts;
    std::map<unsigned, std::map<unsigned, std::vector<unsigned>>> stars;
    std::map<unsigned, Z> minimum;
    std::map<std::string, std::pair<unsigned, unsigned>> labels;
    Degrees wall(unsigned i, unsigned j) const;
    Degrees divisor(const Chart &chart, const Support &support, unsigned i, bool strict) const;
    void finish(V &vertex, const Degrees &degrees, const Chart &chart, unsigned i, const Z &genus) const;

  public:
    explicit Fan(const V &request);
    void coordinate(V &vertex, unsigned i, unsigned j) const;
    // Without a factor the torus section is either integral or a squarefree
    // family of 'count' translates of one primitive character fibre.
    void section(V &vertex, const std::string &label, const Z &count,
                 const local::Polynomial *factor = nullptr) const;
};
} // namespace atlas::surface
