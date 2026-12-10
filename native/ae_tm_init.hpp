#pragma once

#include "local_basis.hpp"
#include <json/value.h>

namespace atlas::local {

// Limits of the TM Init method. Reaching a limit in the exact rank gives the
// status upper_bound (a certified bound, value None), never a wrong number.
struct TmInitOptions {
    // Wall-clock allowance of the whole call (environment ATLAS_TM_INIT_SECONDS).
    double max_seconds = 45;
    // Resident memory above which the exact rank stops (about 4 GB).
    size_t max_resident_bytes = size_t(4) << 30;
    // Columns x^a e_j of filtration weight <= Q0 held by the sparse echelon.
    size_t max_columns = 3000000;
    // Weight vectors whose initial part is examined (at most 3 usable ones).
    unsigned max_candidates = 24;
};

// A_e-codimension of a polynomial map germ (QQ^n,0) -> (QQ^p,0) through a
// quasi-homogeneous initial part f0 for positive source weights: Atlas
// certifies codim f0 and the weight Q0 beyond which N(f0) vanishes, then
// codim f = C - rank_QQ(A) for the finite generator matrix A truncated at
// filtration Q0. See native/ae_tm_init.cpp and native/map-germ-algorithms.md.
Json::Value ae_codimension_tm_init(const Basis& components, const std::vector<std::string>& names,
                                   const TmInitOptions& options = {});

}
