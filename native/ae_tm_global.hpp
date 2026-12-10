#pragma once

#include "local_basis.hpp"
#include <json/value.h>

namespace atlas::local {

// Limits of the TM Global method. A limit that is reached gives "no answer"
// (status no_answer, TM code -2), never a wrong number.
struct TmGlobalOptions {
    // Resident memory (Singular: memmax of AeGlobalLength, 2 GB). Checked
    // inside the module Groebner bases and between the degrees N.
    size_t max_resident_bytes = size_t(2) << 30;
    // Source variables plus target variables handled by the packed monomials.
    size_t max_variables = 30;
    // Components of the k[y]-module (Singular pl = dim O/(f + C) times p).
    size_t max_components = 4000;
};

// A_e-codimension of a polynomial map germ (QQ^n,0) -> (QQ^p,0) by the
// ThomMather method Global (AeCodimFixedXGlobal, mode 2 of
// AeGlobalTargetNormal, regular source): plain elimination with global
// orderings, localised at 0, with the exactness test of AeGlobalExact.
// See native/ae_tm_global.cpp and native/map-germ-algorithms.md.
// ATLAS_TM_GLOBAL_IMPL=old: the previous implementation only. Default (new):
// also the modular global length U modulo a prime < 2^30 (field
// modular_global_length; on graded modules L <= U is proved and checked).
// ATLAS_TM_GLOBAL_CERT=ranks: exact graded ranks instead of the rational
// standard basis; =jets: Macaulay bound L <= U plus exact jets c >= U
// (experimental; both slower than the default on the comparison set).
Json::Value ae_codimension_tm_global(const Basis& components, const std::vector<std::string>& names,
                                     const TmGlobalOptions& options = {});

}
