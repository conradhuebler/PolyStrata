// engine/sycl/src/poly/attend_xe2.hpp - a decoded token's attention on Battlemage in ESIMD (attend_xe2.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace strata::poly::xe2 {

/// STRATA_SYCL_XE2_ATTN=0 turns the kernel off; a test may switch it.
bool& attend_on();

/// attend() (kernels.hpp) for heads of `dim` = 128 or 256 values over an fp16 cache; `cap` floats of `score` hold the partial results.
/// False: not this shape, card or room.
bool attend(sycl::queue& q, int dim, const float* query, const uint16_t* kc, const uint16_t* vc, long long pos, int rows,
               float* score, size_t cap, float* out, int n_head, int kv_heads, float scale, int window, int ring,
               bool whole, const long long* at, long long keys);

/// bie_attend() (bienenelfe.cpp) of a prompt batch, on the XMX engines: a head's sums go in another order, and its query and
/// weights are halves.  False: nothing launched, for another shape or card.
bool bie_batch(sycl::queue& q, const float* qv, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int sel_stride, float* out,
               float scale, int dim, int n_head, int kv_heads, int sink, int recent, long long pos, int rows);

/// The same kernel for a prompt batch's rows that each attend the last `window` keys, in a ring of `ring` rows (0: none).
bool window_batch(sycl::queue& q, const float* qv, const uint16_t* kc, const uint16_t* vc, float* out, float scale, int dim, int n_head,
                  int kv_heads, int window, int ring, long long pos, int rows);

// A batch of rows of attention over the keys sel's rows name (-1: none), the first dense_rows over all keys up to their
// own, 16 heads of 256 values on one KV head (NemoChonk's), on the XMX engines; false if the caller must do it.
bool sel_batch(sycl::queue& q, const float* qv, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int sel_stride, int top_k,
               int dense_rows, long long pos, int rows, int n_head, int dim, float scale, float* out);

// A batch of rows of attention over all keys up to their own, 8 heads of 256 values a KV head, on the XMX engines; false if
// the caller must do it.
bool all_batch(sycl::queue& q, const float* qv, const uint16_t* kc, const uint16_t* vc, long long pos, int rows, int n_head, int kv_heads,
               int dim, float scale, float* out);

// NemoChonk's idx_score4() on the XMX engines: every key's score for each token, four heads of 128 values; false if the
// caller must do it.
bool idx_score(sycl::queue& q, const float* qx, const float* w, const uint16_t* keys, float* score, int score_stride, int rows,
               long long pos, float wscale);

// NemoChonk's idx_topk() in ESIMD, the same keys; false if the caller must do it.
bool idx_topk(sycl::queue& q, const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top, long long pos, int rows);

// NemoChonk's gdp_recurrence() of a prompt batch in ESIMD, two columns of a head's state a thread; false if the caller
// must do it.
bool gdp_batch(sycl::queue& q, const float* qn, const float* kn, const float* vv, const float* alpha, const float* beta, const float* dt,
               const float* ssm_a, float* s, float* out, int rows, int heads, int dim, int v_dim, int r, float* snap, size_t snap_stride,
               unsigned snaps);

// The convolution of a prompt batch's queries, keys and values in a GDP layer, its activation and the norms of the heads
// of 128 queries and keys: conv4_silu() of each and l2_norm_rows() in one launch; false if the caller must do it.
bool conv_norm_batch(sycl::queue& q, const float* qx, const float* kx, const float* vx, float* state, const float* w, float* out, int q_ch,
                     int k_ch, int v_ch, int rows, float eps, float q_scale, float k_scale);

}  // namespace strata::poly::xe2
