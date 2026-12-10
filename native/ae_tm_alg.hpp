#pragma once

#include "local_basis.hpp"
#include <json/value.h>

namespace atlas::local {

// Limits of the TM AeAlg method. A limit that is reached gives "no answer"
// (status no_answer, TM code -2), never a wrong number.
struct TmAlgOptions {
    // Largest data degree K tried (AeAlg's budget, default 40).
    unsigned budget = 40;
    // Modular guidance: the whole run modulo 536870879 first, then QQ at its K.
    bool modular = true;
    // Columns of F/m^K F = (QQ[y]/m^K)^(rp) held by the certificate echelon.
    size_t max_columns = 4000000;
    // Resident memory after a degree K without certificate.
    size_t max_resident_bytes = size_t(2) << 30;
};

// A_e-codimension of a polynomial map germ (QQ^n,0) -> (QQ^p,0), n <= p, by
// the ThomMather method AeAlg (AeAlgCodim of AeAlg.lib, target filtration):
// O_n as a free module over QQ[[y_1..y_n]] through n finite components fhat,
// described by multiplication matrices modulo m^K that are improved from one K
// to the next; TA_e f is represented in that description and the value is
// certified by Nakayama over the target when m^(K-1) theta(f) lies in
// TA_e f + m^K theta(f). See native/ae_tm_alg.cpp and
// native/map-germ-algorithms.md.
Json::Value ae_codimension_tm_alg(const Basis& components, const std::vector<std::string>& names,
                                  const TmAlgOptions& options = {});

}
