// Compile-time checks that the binding TUs share libactionet's Armadillo and
// OpenMP configuration. This TU defines no symbols.

// Checked before any include: these must arrive as compile definitions from
// the actionet target, not from whichever header happens to be included first.
#ifndef ARMA_DONT_USE_WRAPPER
#error "ARMA_DONT_USE_WRAPPER must be a PUBLIC compile definition of the actionet target"
#endif
#ifndef ARMA_64BIT_WORD
#error "ARMA_64BIT_WORD must be a PUBLIC compile definition of the actionet target"
#endif

#include "wp_utils.h"

#if !defined(ARMA_USE_OPENMP)
#error "Armadillo OpenMP support is disabled in the bindings; OpenMP flags must reach every binding TU"
#endif

static_assert(sizeof(arma::uword) == 8, "arma::uword must be 64-bit (ARMA_64BIT_WORD) to match libactionet");
