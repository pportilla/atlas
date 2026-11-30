// The positions of the standard monomials of one graded piece of a Jacobian
// ring, keyed by their complete exponent vectors.
//
// A key holds every byte of every exponent, so two exponent vectors of one
// length have equal keys exactly when they are equal. Lookup compares whole
// keys: two keys may share a hash value without sharing an entry.
#ifndef ATLAS_MONOMIAL_INDEX_HPP
#define ATLAS_MONOMIAL_INDEX_HPP

#include <flint/flint.h>

#include <cstddef>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace atlas::jacobian {

using MonomialIndex = std::unordered_map<std::string, size_t>;

inline std::string exponent_key(const std::vector<ulong>& e) {
    std::string key(e.size() * sizeof(ulong), '\0');
    if (!e.empty()) std::memcpy(&key[0], e.data(), key.size());
    return key;
}

// index[key(monomials[i])] = i. False, with the index unchanged from the
// first repeated vector on, when a vector occurs twice.
inline bool index_monomials(const std::vector<std::vector<ulong>>& monomials, MonomialIndex& index) {
    index.reserve(index.size() + monomials.size());
    for (size_t i = 0; i < monomials.size(); ++i)
        if (!index.emplace(exponent_key(monomials[i]), i).second) return false;
    return true;
}

}  // namespace atlas::jacobian

#endif
