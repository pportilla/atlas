#pragma once

#include "local_basis.hpp"
#include <json/value.h>

namespace atlas::local {

// Limits of the TM Filt method. A limit that is reached gives "no answer"
// (status no_answer, TM code -2), never a wrong number.
struct TmFiltOptions {
    // dim theta/(tf(theta_n) + m^D theta) allowed in a pass (Singular vmax).
    size_t max_quotient = 30000;
    // Resident memory after a pass without certificate (Singular memMB).
    size_t max_resident_bytes = size_t(2) << 30;
    // Columns of the jet space (O_n/m^D)^p held by the Atlas echelon.
    size_t max_columns = 4000000;
};

// A_e-codimension of a polynomial map germ (QQ^n,0) -> (QQ^p,0) by the
// ThomMather method Filt (AeCodimFixedXFilt with a regular source): linear
// algebra in theta(f)/m^D theta(f) for increasing D, certified by Lemma 6.3
// of Mond-Nuno. See native/ae_tm_filt.cpp and native/map-germ-algorithms.md.
Json::Value ae_codimension_tm_filt(const Basis& components, const std::vector<std::string>& names,
                                   const TmFiltOptions& options = {});

}
