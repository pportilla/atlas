#pragma once

#include "local_basis.hpp"
#include <optional>

namespace atlas {
// I : by^infinity in QQ[x_0..x_{width-1}] for by nonzero, computed by the
// packed operation "saturate" of atlas_ideal: the reduced lexicographic
// basis, monic, largest head first (the reduced grevlex basis when by is
// constant). Nothing when the ring or a degree lies outside the packed range.
std::optional<local::Basis> packed_saturation(const local::Basis& ideal, const local::Polynomial& by, size_t width);
}
