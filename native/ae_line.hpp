#pragma once

#include "local_basis.hpp"

namespace atlas::local {
// A positive answer certifies infinite extended codimension by restriction.
// The oblique pass tries additional rational directions in a binary source.
bool ae_line_obstruction(const Basis& map, size_t variables, bool oblique);
}
