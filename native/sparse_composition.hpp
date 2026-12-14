#pragma once

#include "primary_decomposition.hpp"
#include "sparse_flint.hpp"

namespace atlas::local {

// Exact fallback for chart pullbacks and translations of a number-field
// polynomial. The two polynomial rings may have different dimensions and
// monomial orders. Only the finite support of each input is traversed.
inline void sparse_composition(fmpq_mpoly_t out, const fmpq_mpoly_t f,
                               const std::vector<fmpq_mpoly_struct*>& images,
                               const fmpq_mpoly_ctx_t source, const fmpq_mpoly_ctx_t target) {
    const size_t width = fmpq_mpoly_ctx_nvars(target);
    SparseFlintRing domain(fmpq_mpoly_ctx_nvars(source), fmpq_mpoly_ctx_ord(source));
    SparseFlintRing codomain(width, fmpq_mpoly_ctx_ord(target));
    std::vector<std::map<mpz_class, Polynomial>> powers(images.size());
    Polynomial sum;
    for (const auto& [e,c] : domain.read(f)) {
        Polynomial term{{Powers(width),c}};
        for (size_t j=0; j<e.size() && !term.empty(); ++j) if (e[j]) {
            auto [it, fresh] = powers[j].try_emplace(e[j]);
            if (fresh) it->second = primary::power(codomain.read(images[j]),e[j],width);
            term = primary::multiply(term,it->second);
        }
        for (const auto& [p,b] : term)
            if ((sum[p] += b) == 0) sum.erase(p);
    }
    codomain.write(out,sum);
}

} // namespace atlas::local
