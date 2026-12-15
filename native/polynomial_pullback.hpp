#pragma once
#include "primary_decomposition.hpp"

namespace atlas::primary {

// Simultaneous substitution through an ordered list of coordinate images.
inline Polynomial substitute_all(const Polynomial& germ, const Basis& h, size_t n) {
    std::vector<std::map<mpz_class, Polynomial>> powers(h.size());
    Polynomial result;
    for (const auto& [a, c] : germ) {
        Polynomial term{{Powers(n), c}};
        for (size_t i = 0; i < h.size(); ++i) {
            if (a[i] == 0) continue;
            auto it = powers[i].find(a[i]);
            if (it == powers[i].end()) it = powers[i].emplace(a[i], primary::power(h[i], a[i], n)).first;
            term = primary::multiply(term, it->second);
        }
        for (const auto& [e, v] : term) if ((result[e] += v) == 0) result.erase(e);
    }
    return result;
}

} // namespace atlas::primary
