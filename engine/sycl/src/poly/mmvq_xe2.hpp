// engine/sycl/src/poly/mmvq_xe2.hpp - one-column products on Battlemage with ESIMD block loads (mmvq_xe2.cpp).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace strata::kernels::xe2 {

/// STRATA_SYCL_XE2_MMVQ=0 turns these kernels off; a test may switch them.
bool& on();

/// y[i] = W[i] x[i] for up to 8 Q8_0 matrices in one launch, of 512, 1536, 2048, 2560, 3072, 3584, 4096, 6144 or 12288
/// inputs.  False: not these shapes or this card.
bool q8_many(sycl::queue& q, const void* const* w, const void* const* x, float* const* y, const int* n_out, int count,
             int n_in);
/// Y = W X for one Q8_0 matrix and 2 to 4 columns, back to back in x and y: a column's bits are q8_many()'s.
bool q8_cols(sycl::queue& q, const void* const* w, const void* x, float* const* y, const int* n_out, int count, int n_in, int cols);
/// y[i] = W[i] x[i] for `count` MXFP4 matrices of one shape, 768 or 4096 inputs.
bool mxfp4_slots(sycl::queue& q, const void* const* w, const void* const* x, float* const* y, int count, int n_in,
                 int n_out);

/// y = W x for Q2_K, Q3_K, Q5_K and Q6_K matrices (ggml types 10, 11, 13, 14): one at w, or with a table the `count` matrices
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
/// y[i] = W[i] x for up to 8 matrices of one type (q8_many()'s or k_product()'s) in one launch, the bits of each alone.
bool same_x(sycl::queue& q, int ty, const void* const* w, const void* x, float* const* y, const int* n_out, int count, int n_in, int cols = 1);

/// Y = W X for one Q2_K, Q3_K or Q6_K matrix and 2 to 4 columns, back to back in x and y: a column's bits are
/// k_product()'s.
bool k_cols(sycl::queue& q, int ty, const void* const* w, const void* x, float* const* y, const int* n_out, int count, int n_in, int cols);

/// RMS norms of rows of 2560 (Kolibri 1) or 2048 values (Ornith), a launch for a chain of them; null pointers leave a step out:
/// v = x, or with experts acc + sum of wts[k] x[k] over `used` rows; with w1, v = r + norm(v) w1, stored to r; experts
/// without w1: v = r + acc gate + sum, stored to r (gate: a factor a row, or null); else with `r` alone v = r (+ x, stored to r); then with y, y = norm(v) w2 and its Q8_1 blocks.  The bits of rms_norm(),
/// moe_sum(), axpy() and native_add_rms_norm_q8_1(), but for one Q8_1 code in some 70 million, a step beside.
struct NormChain {
    const float* x = nullptr;
    const float* wts = nullptr;
    const float* acc = nullptr;
    const float* gate = nullptr;
    int used = 0;
    const float* w1 = nullptr;
    float* r = nullptr;
    const float* w2 = nullptr;
    float* y = nullptr;
    void* yq = nullptr;
    int rows = 1;
    float eps = 0;
};
bool norm_chain(sycl::queue& q, const NormChain& c, int n);

/// y = W x for an F32 matrix of 2560 or 2048 inputs (the routers of Kolibri 1 and Ornith) and up to 8 rows of x, the
/// bits of strata::poly::gemv_f32().
bool gemv_f32(sycl::queue& q, const float* w, const float* x, float* y, int n_in, int n_out, int rows);

/// A prompt batch's experts on the XMX engines, MXFP4 with 768 or 4096 inputs, as halves.  Whether they take rows
/// of K values in the room xq: the rows' writers (nemochonk_kernels.cpp) and mxfp4_grouped() ask the same.
/// STRATA_SYCL_XE2_PROMPT=0: never.
bool& prompt_on();
bool prompt_rows(sycl::queue& q, int K, const void* xq);
/// The input that place i of a block of 32 in xq holds.  An XMX instruction multiplies pairs of neighbours, and MXFP4's
/// codes 16 bits apart become its pairs without a shuffle: inputs k and k + 2, then those 16 further on.
inline size_t prompt_place(size_t i) { return i / 8 * 4 + (i >> 2 & 1) + (i >> 1 & 1) * 16 + (i & 1) * 2; }
/// Matrix m = W + at[m] (n_out x K, n_out a multiple of 32) times rows bounds[m] .. bounds[m + 1] of xq, into Y + row * ldy.
void mxfp4_grouped(sycl::queue& q, const void* W, const int64_t* at, int n_out, int K, int n_mats, const void* xq,
                   const int32_t* bounds, int64_t total_rows, int max_rows, float* Y, int64_t ldy, void* act = nullptr, float limit = 0);
/// Its neighbours for 768 values a row, false if the caller must do it: rows ids[r] (null: r) of x into xq, and
/// gqa_reduce().  With `act` mxfp4_grouped() writes no Y but its squared ReLU of `limit`, as the next product's xq.
bool prompt_place_rows(sycl::queue& q, const float* x, const int32_t* ids, int64_t ld, int rows, int K, void* xq);
bool prompt_reduce(sycl::queue& q, const float* delta, const int32_t* off, const int32_t* idx, const float* w, int n_tokens, int latent, float* out);

}  // namespace strata::kernels::xe2
