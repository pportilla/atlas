// Resultants by evaluation, batched modular determinants and interpolation
// (layer L4 of native/DEVICE.md).
#pragma once

#include <gmp.h>
#include <flint/fmpq_mpoly.h>

namespace atlas::device_algebra {

// r = Res_v(f, g), the determinant of the Sylvester matrix of the formal
// degrees in x_v. Returns false, leaving r untouched, unless the request's
// device runtime takes the computation; callers then use FLINT.
bool resultant(fmpq_mpoly_t r, const fmpq_mpoly_t f, const fmpq_mpoly_t g, slong v, const fmpq_mpoly_ctx_t ctx);

}  // namespace atlas::device_algebra
