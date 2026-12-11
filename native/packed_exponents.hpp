// Eight exponent bytes in lexicographic order. The high bit of each byte is
// reserved so addition detects overflow and subtraction tests divisibility.
#pragma once
#include "local_basis.hpp"
#include <cstdint>

namespace atlas::packed_exponents {
using Word = std::uint64_t;
constexpr Word guard = 0x8080808080808080ULL;
constexpr Word invalid = ~Word(0);

inline Word pack(const local::Powers &powers, bool lex = true) {
    if (powers.size() > 8)
        return invalid;
    Word result = 0;
    for (size_t j = 0; j < powers.size(); ++j) {
        const auto &k = powers[lex ? j : powers.size() - 1 - j];
        if (k < 0 || k > 127)
            return invalid;
        result = (result << 8) | k.get_ui();
    }
    return result;
}

inline bool divides(Word divisor, Word power) {
    return (((power | guard) - divisor) & guard) == guard;
}
} // namespace atlas::packed_exponents
