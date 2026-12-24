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

/// y = W x for Q2_K, Q3_K and Q6_K matrices (ggml types 10, 11, 14): one at w, or with a table the `count` matrices
/// table[ids[j]] + offset times the vectors x + j / x_every * x_stride into y + j * y_stride (MmvqIds).
struct KProduct {
    const void* w = nullptr;
    const void* const* table = nullptr;
    const int32_t* ids = nullptr;
    size_t offset = 0;
    const void* x = nullptr;
    size_t x_stride = 0;
    int x_every = 1;
    float* y = nullptr;
    size_t y_stride = 0;
    int count = 1;
};
bool k_product(sycl::queue& q, int ty, const KProduct& p, int n_in, int n_out);

/// A prompt batch's experts on the XMX engines, MXFP4 with 768 or 4096 inputs rounded to 8 bits.  Whether they take rows
/// of K values in the room xq: the rows' writers (nemochonk_kernels.cpp) and mxfp4_grouped() ask the same.
/// STRATA_SYCL_XE2_PROMPT=0: never.
bool& prompt_on();
bool prompt_rows(sycl::queue& q, int K, const void* xq);
/// Where the rows' scales begin in xq (a float for 32 values); before them the codes, K bytes a row.
inline size_t prompt_scales_at(int64_t rows, int K) { return (size_t(rows) * size_t(K) + 63) / 64 * 64; }
/// Matrix m = W + at[m] (n_out x K) times rows bounds[m] .. bounds[m + 1] of xq, into Y + row * ldy.
void mxfp4_grouped(sycl::queue& q, const void* W, const int64_t* at, int n_out, int K, int n_mats, const void* xq,
                   const int32_t* bounds, int64_t total_rows, int max_rows, float* Y, int64_t ldy);

}  // namespace strata::kernels::xe2
