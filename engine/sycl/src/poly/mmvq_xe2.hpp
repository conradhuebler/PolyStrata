// engine/sycl/src/poly/mmvq_xe2.hpp - one-column products on Battlemage with ESIMD block loads (mmvq_xe2.cpp).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace strata::kernels::xe2 {

/// STRATA_SYCL_XE2_MMVQ=0 turns these kernels off; a test may switch them.
bool& on();

/// y[i] = W[i] x[i] for `count` Q8_0 matrices of 3072 inputs in one launch.  False: not these shapes or this card.
bool q8_many(sycl::queue& q, const void* const* w, const void* const* x, float* const* y, const int* n_out, int count,
             int n_in);
/// y[i] = W[i] x[i] for `count` MXFP4 matrices of one shape, 768 or 4096 inputs.
bool mxfp4_slots(sycl::queue& q, const void* const* w, const void* const* x, float* const* y, int count, int n_in,
                 int n_out);

}  // namespace strata::kernels::xe2
