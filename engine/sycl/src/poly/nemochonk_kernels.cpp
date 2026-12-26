// engine/sycl/src/poly/nemochonk_kernels.cpp - Mistral 5 Nano's (NemoChonk) kernels on SYCL: src/poly/nemochonk_kernels.cu's
// entry points, layer_norm(), and gemm_iq_i8_grouped() for its prompt experts.
//
// A CUDA block is a work-group and a warp a sub-group of 32, as in the other files here.  What differs from the CUDA:
//   - a sub-group's sum is reduce_over_group(), so the last bits of a sum are not CUDA's;
//   - the prompt's experts run on the XMX engines (Mmq::mul_at(), mmvq.cpp), whose input is the rows as halves: the
//     activations are not rounded to 8 bits on the way.  i8_quantize_q8() and sqrelu_i8_quantize_q8() write that form.
//     On Battlemage MXFP4 experts have a faster kernel (xe2::mxfp4_grouped()), which reads halves in an order of its own;
//   - idx_topk() stands for idx_select(): the same keys, in the order of their positions and not of their scores (the
//     attention sums over them), without the ranking of every key against every other.
#include "attend_xe2.hpp"
#include "dev.hpp"
#include "mmvq_xe2.hpp"

#include "poly/mmq.hpp"
#include "poly/nemochonk_kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
size_t mmq_halves_at(int64_t rows, int64_t cols);   // mmvq.cpp: where Mmq::quantize() writes a batch's halves

namespace {
using namespace strata::sycl_dev;

inline sycl::sub_group sgrp() { return sycl::ext::oneapi::this_work_item::get_sub_group(); }
inline float sg_sum(float x) { return sycl::reduce_over_group(sgrp(), x, sycl::plus<float>()); }
inline float sg_max(float x) { return sycl::reduce_over_group(sgrp(), x, sycl::maximum<float>()); }
template <class It> inline float wg_sum(float x, const It& it) {
    return sycl::reduce_over_group(it.get_group(), x, sycl::plus<float>());
}

// a launch of sub-groups of 32 with `floats` floats of local memory a work-group
template <class K> void with_local(void* stream, sycl::nd_range<3> r, size_t floats, K k) {
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> loc(sycl::range<1>(floats), h);
        h.parallel_for(r, [=](sycl::nd_item<3> it) STRATA_SG32 {
            k(it, loc.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });
}
template <class K> void launch(void* stream, sycl::nd_range<3> r, K k) {
    q(stream).parallel_for(r, [=](sycl::nd_item<3> it) STRATA_SG32 { k(it); });
}

struct Q80 { sycl::half d; int8_t qs[32]; };
struct Q81 { sycl::half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q80) == 34 && sizeof(Q81) == 36, "Q8_0 / Q8_1 blocks");

constexpr float kHalfMax = 65504.0f;
inline float finite_half(float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }

// value i of a vector into its Q8_1 blocks, mmvq.cpp's quantize_value() arithmetic; the 32 lanes hold one block
inline void q81_store(float xi, size_t i, void* xq) {
    const float amax = sg_max(sycl::fabs(xi)), sum = sg_sum(xi);
    const float d = finite_half(amax / 127.0f);
    int8_t v = 0;
    if (amax != 0.0f) {
        const float r = sycl::round(xi / d);
        v = (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
    }
    Q81* y = static_cast<Q81*>(xq) + i / 32;
    y->qs[i % 32] = v;
    if (i % 32 == 0) y->ds = sycl::half2(sycl::half(d), sycl::half(finite_half(sum)));
}

inline float sqrelu(float x, float limit) {
    const float t = sycl::tanh(x / limit);
    const float z = t > 0.0f ? t * limit : 0.0f;
    return z * z;
}
inline float softplus(float x) { return x > 20.0f ? x : sycl::log1p(sycl::exp(x)); }

// threads for a row of n values: 128 .. 1024 (kernels.cu's sum_threads())
int row_threads(int n) {
    int t = 128;
    while (t < 1024 && t * 4 < n) t *= 2;
    return t;
}
struct F3 { float v[3]; };
inline float read3(const float* p, const float* w, size_t n) { return w[0] * p[0] + w[1] * p[n] + w[2] * p[2 * n]; }
inline void write3(float* p, const float* mix, const float* w, float u, size_t n) {
    const float a = p[0], b = p[n], c = p[2 * n];
    p[0] = mix[0] * a + mix[1] * b + mix[2] * c + w[0] * u;
    p[n] = mix[3] * a + mix[4] * b + mix[5] * c + w[1] * u;
    p[2 * n] = mix[6] * a + mix[7] * b + mix[8] * c + w[2] * u;
}
}  // namespace

void layer_norm(const float* x, const float* w, const float* b, float* y, int n, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    launch(stream, grid(rows, 1, 1, 128), [=](const sycl::nd_item<3>& it) {
        const Cu c{it};
        const float* xr = x + size_t(c.bx()) * n;
        float* yr = y + size_t(c.bx()) * n;
        float s = 0.0f, v = 0.0f;
        for (int i = c.tx(); i < n; i += c.dx()) s += xr[i];
        const float mean = wg_sum(s, it) / float(n);
        for (int i = c.tx(); i < n; i += c.dx()) v += (xr[i] - mean) * (xr[i] - mean);
        const float scale = 1.0f / sycl::sqrt(wg_sum(v, it) / float(n) + eps);
        for (int i = c.tx(); i < n; i += c.dx()) yr[i] = (xr[i] - mean) * scale * w[i] + b[i];
    });
}

namespace nemochonk {

// ---- the three residual streams

void hc3_sum(const float* r, const float* w, float* cur, int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    const size_t n = size_t(n_embd);
    q(stream).parallel_for(sycl::range<2>(size_t(rows), n), [=](sycl::id<2> id) {
        cur[id[0] * n + id[1]] = read3(r + id[0] * 3 * n + id[1], w, n);
    });
}

void hc3_write(float* r, const float* mix, const float* w, const float* update, int n_embd, int rows, void* stream,
               const float* extra) {
    if (rows <= 0) return;
    const size_t n = size_t(n_embd);
    q(stream).parallel_for(sycl::range<2>(size_t(rows), n), [=](sycl::id<2> id) {
        const size_t at = id[0] * n + id[1];
        write3(r + id[0] * 3 * n + id[1], mix, w, extra ? update[at] + extra[at] : update[at], n);
    });
}

namespace {
// xi into what the next product reads: its Q8_1 block, or with HALF the half Mmq::quantize() makes of it
template <bool HALF> inline void put_rounded(float xi, size_t i, void* xq) {
    if constexpr (HALF) static_cast<sycl::half*>(xq)[i] = sycl::half(sycl::clamp(xi, -kHalfMax, kHalfMax));
    else q81_store(xi, i, xq);
}
template <bool HALF>
void pre_norm(const float* r, const float* wa, const float* attn_norm, const float* wm, const float* moe_norm,
                  float* xn, float* shortcut, void* xq, int n_embd, int rows, float eps, void* stream, void* xq_short) {
    if (rows <= 0) return;
    const bool dual = shortcut && wm;
    launch(stream, grid(rows, 1, 1, row_threads(n_embd)), [=](const sycl::nd_item<3>& it) {
        const Cu c{it};
        const size_t n = size_t(n_embd), t = size_t(c.bx());
        const float* p = r + t * 3 * n;
        float sa = 0.0f, sb = 0.0f;
        for (size_t d = c.tx(); d < n; d += c.dx()) {
            const float a = read3(p + d, wa, n);
            sa += a * a;
            if (dual) {
                const float b = read3(p + d, wm, n);
                sb += b * b;
            }
        }
        const float ka = 1.0f / sycl::sqrt(wg_sum(sa, it) / float(n) + eps);
        const float kb = dual ? 1.0f / sycl::sqrt(wg_sum(sb, it) / float(n) + eps) : 0.0f;
        for (size_t d = c.tx(); d < n; d += c.dx()) {
            const float a = read3(p + d, wa, n) * ka, xi = attn_norm ? a * attn_norm[d] : a;
            xn[t * n + d] = xi;
            if (xq) put_rounded<HALF>(xi, t * n + d, xq);
            if (dual) {
                const float b = read3(p + d, wm, n) * kb, xs = moe_norm ? b * moe_norm[d] : b;
                shortcut[t * n + d] = xs;
                if (xq_short) put_rounded<HALF>(xs, t * n + d, xq_short);
            }
        }
    });
}

template <bool HALF>
void write_ffn_norm(float* r, const float* mix, const float* w, const float* update, const float* w_ffn_read,
                        const float* ffn_norm, float* xn, void* xq, int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    launch(stream, grid(rows, 1, 1, row_threads(n_embd)), [=](const sycl::nd_item<3>& it) {
        const Cu c{it};
        const size_t n = size_t(n_embd), t = size_t(c.bx());
        float* p = r + t * 3 * n;
        float ss = 0.0f;
        for (size_t d = c.tx(); d < n; d += c.dx()) {
            write3(p + d, mix, w, update[t * n + d], n);
            const float v = read3(p + d, w_ffn_read, n);
            ss += v * v;
        }
        const float k = 1.0f / sycl::sqrt(wg_sum(ss, it) / float(n) + eps);
        for (size_t d = c.tx(); d < n; d += c.dx()) {
            const float v = read3(p + d, w_ffn_read, n) * k, xi = ffn_norm ? v * ffn_norm[d] : v;
            xn[t * n + d] = xi;
            if (xq) put_rounded<HALF>(xi, t * n + d, xq);
        }
    });
}
// where the halves of a batch's rows lie in xq
inline void* halves_in(void* xq, int rows, int cols) { return xq ? static_cast<uint8_t*>(xq) + mmq_halves_at(rows, cols) : nullptr; }
}  // namespace

void hc3_pre_norm(const float* r, const float* wa, const float* attn_norm, const float* wm, const float* moe_norm,
                  float* xn, float* shortcut, void* xq, int n_embd, int rows, float eps, void* stream, void* xq_short) {
    pre_norm<false>(r, wa, attn_norm, wm, moe_norm, xn, shortcut, xq, n_embd, rows, eps, stream, xq_short);
}
void hc3_pre_norm_half(const float* r, const float* wa, const float* attn_norm, const float* wm, const float* moe_norm,
                       float* xn, float* shortcut, void* xq, int n_embd, int rows, float eps, void* stream, void* xq_short) {
    pre_norm<true>(r, wa, attn_norm, wm, moe_norm, xn, shortcut, halves_in(xq, rows, n_embd), n_embd, rows, eps, stream,
                   halves_in(xq_short, rows, n_embd));
}
void hc3_write_ffn_norm(float* r, const float* mix, const float* w, const float* update, const float* w_ffn_read,
                        const float* ffn_norm, float* xn, void* xq, int n_embd, int rows, float eps, void* stream) {
    write_ffn_norm<false>(r, mix, w, update, w_ffn_read, ffn_norm, xn, xq, n_embd, rows, eps, stream);
}
void hc3_write_ffn_norm_half(float* r, const float* mix, const float* w, const float* update, const float* w_ffn_read,
                             const float* ffn_norm, float* xn, void* xq, int n_embd, int rows, float eps, void* stream) {
    write_ffn_norm<true>(r, mix, w, update, w_ffn_read, ffn_norm, xn, halves_in(xq, rows, n_embd), n_embd, rows, eps, stream);
}

void hc3_head_norm(const float* r, const float* w_head_read, const float* out_norm, float* h, int n_embd, int rows,
                   float eps, void* stream) {
    hc3_pre_norm(r, w_head_read, out_norm, nullptr, nullptr, h, nullptr, nullptr, n_embd, rows, eps, stream, nullptr);
}

// ---- activations and norms

void sqrelu_clamp(const float* x, float* y, int n, float limit, void* stream) {
    if (n <= 0) return;
    q(stream).parallel_for(sycl::range<1>(size_t(n)), [=](sycl::id<1> i) { y[i] = sqrelu(x[i], limit); });
}

void sqrelu_half(const float* x, void* xq, int rows, int cols, float limit, void* stream) {
    if (rows <= 0) return;
    if (cols % 8) throw std::invalid_argument("nemochonk sqrelu_half: whole groups of 8");
    auto* y = static_cast<sycl::half*>(halves_in(xq, rows, cols));
    q(stream).parallel_for(sycl::range<1>(size_t(rows) * cols / 8), [=](sycl::id<1> id) {
        const sycl::vec<float, 8> v = *reinterpret_cast<const sycl::vec<float, 8>*>(x + id[0] * 8);
        sycl::vec<sycl::half, 8> h;
#pragma unroll
        for (int k = 0; k < 8; ++k) h[k] = sycl::half(sycl::fmin(sqrelu(v[k], limit), kHalfMax));
        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(y + id[0] * 8) = h;
    });
}

void sqrelu_q8_1(const float* x, void* x_q8, int n, float limit, void* stream) {
    if (n <= 0) return;
    if (n % 32) throw std::invalid_argument("nemochonk sqrelu_q8_1: whole blocks of 32");
    launch(stream, grid(unsigned(n / 32), 1, 1, 32), [=](const sycl::nd_item<3>& it) {
        const size_t i = it.get_global_id(2);
        q81_store(sqrelu(x[i], limit), i, x_q8);
    });
}

void l2_norm_qk_decode(float* q0, float* k0, int q_rows, int k_rows, int width, float eps, float q_scale, float k_scale,
                       void* stream) {
    if (q_rows + k_rows <= 0) return;
    launch(stream, grid(unsigned(q_rows + k_rows), 1, 1, 32), [=](const sycl::nd_item<3>& it) {
        const Cu c{it};
        const bool is_q = c.bx() < q_rows;
        float* p = is_q ? q0 + size_t(c.bx()) * width : k0 + size_t(c.bx() - q_rows) * width;
        float v = 0.0f;
        for (int i = c.tx(); i < width; i += 32) v += p[i] * p[i];
        const float s = (is_q ? q_scale : k_scale) / sycl::sqrt(sg_sum(v) + eps);
        for (int i = c.tx(); i < width; i += 32) p[i] *= s;
    });
}
void l2_norm_rows(float* x, int rows, int width, float eps, float extra_scale, void* stream) {
    l2_norm_qk_decode(x, nullptr, rows, 0, width, eps, extra_scale, 0.0f, stream);
}

// ---- GDP: the recurrent layers

void gdp_conv3_silu_decode(const float* q_in, const float* k_in, const float* v_in, float* q_state, float* k_state,
                           float* v_state, const float* q_w, const float* k_w, const float* v_w, float* q_out,
                           float* k_out, float* v_out, int q_channels, int k_channels, int v_channels, void* stream) {
    const int total = q_channels + k_channels + v_channels;
    if (total <= 0) return;
    q(stream).parallel_for(sycl::range<1>(size_t(total)), [=](sycl::id<1> id) {
        int c = int(id[0]);
        const float *x = q_in, *w = q_w;
        float *st = q_state, *out = q_out;
        if (c >= q_channels + k_channels) c -= q_channels + k_channels, x = v_in, w = v_w, st = v_state, out = v_out;
        else if (c >= q_channels) c -= q_channels, x = k_in, w = k_w, st = k_state, out = k_out;
        w += size_t(c) * 4;
        st += size_t(c) * 3;
        const float s0 = st[0], s1 = st[1], s2 = st[2], v = x[c];
        const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + v * w[3];
        st[0] = s1, st[1] = s2, st[2] = v;
        out[c] = y * sigmoid(y);
    });
}

// gdp_conv3_silu_decode() and l2_norm_qk_decode() in one launch, their bits: a sub-group a row of q and of k, then 32
// channels of v a sub-group.  Up to 4 tokens: out holds all of theirs of q, then of k, then of v, and the convolution's
// state after token t goes to a snapshot, as conv4_silu() has it.
void gdp_conv3_norm_decode(const float* q_in, const float* k_in, const float* v_in, float* state, const float* w, float* out, int q_rows, int k_rows, int width,
                           int v_channels, float eps, float q_scale, float k_scale, void* stream, int tokens, float* snap, size_t snap_stride, unsigned snaps) {
    if (width % 32 || v_channels % 32 || tokens < 1 || tokens > 4) throw std::invalid_argument("nemochonk gdp_conv3_norm_decode: whole sub-groups, 1 to 4 tokens");
    const int rows = q_rows + k_rows;
    const auto go = [&](auto count) {   // a kernel a number of tokens
    constexpr int T = decltype(count)::value;
    launch(stream, grid(unsigned(rows + v_channels / 32), 1, 1, 32), [=](const sycl::nd_item<3>& it) {
        const Cu c{it};
        const bool norm = c.bx() < rows, isq = c.bx() < q_rows;
        const size_t qn = size_t(q_rows) * width, kn = size_t(k_rows) * width;
        // channel base + i of q, k and v counted through is channel own + i of its part
        const size_t base = norm ? size_t(c.bx()) * width : size_t(rows) * width + size_t(c.bx() - rows) * 32;
        const size_t own = base - (isq ? 0 : norm ? qn : qn + kn), all = isq ? qn : norm ? kn : size_t(v_channels);
        const float* x = (isq ? q_in : norm ? k_in : v_in) + own;
        float* y = out + (isq ? 0 : norm ? qn : qn + kn) * T + own;
        const int n = norm ? width : 32;
        float ss[T] = {};
        for (int i = c.tx(); i < n; i += 32) {
            const float* wc = w + (base + i) * 4;
            float* st = state + (base + i) * 3;
            float s0 = st[0], s1 = st[1], s2 = st[2];
            for (int t = 0; t < T; ++t) {
                const float v = x[t * all + i];
                const float a = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3], o = a * sigmoid(a);
                s0 = s1, s1 = s2, s2 = v;
                y[t * all + i] = o;
                ss[t] += o * o;
                if (snap && (snaps >> t & 1u)) {
                    float* m = snap + size_t(sycl::popcount(snaps & ((1u << t) - 1u))) * snap_stride + (base + i) * 3;
                    m[0] = s0, m[1] = s1, m[2] = s2;
                }
            }
            st[0] = s0, st[1] = s1, st[2] = s2;
        }
        if (!norm) return;
        for (int t = 0; t < T; ++t) {
            const float s = (isq ? q_scale : k_scale) / sycl::sqrt(sg_sum(ss[t]) + eps);
            for (int i = c.tx(); i < n; i += 32) y[t * all + i] *= s;
        }
    });
    };
    using std::integral_constant;
    if (tokens == 1) go(integral_constant<int, 1>{});
    else if (tokens == 2) go(integral_constant<int, 2>{});
    else if (tokens == 3) go(integral_constant<int, 3>{});
    else go(integral_constant<int, 4>{});
}

namespace {
// A sub-group owns two columns of a head's state and runs the updates of every token on them, its PER * 32 values of
// a column in registers; the next update's operands are loaded while this one is computed.
// COLS 1: one column a sub-group (a prompt batch's: twice the threads, the same sums).
template <int PER, int COLS = 2>
inline void gdp_columns(int h, int j, int lane, const float* qn, const float* kn, const float* vv, const float* alpha,
                        const float* beta, const float* dt, const float* ssm_a, float* s, float* out, int steps, int heads,
                        int dim, int v_dim, int r, float* snap, size_t snap_stride, unsigned snaps, size_t out_row) {
    const bool two = COLS == 2 && j + 1 < v_dim;
    const size_t k_row = size_t(heads) * dim, v_row = size_t(heads) * v_dim;
    const size_t k_at = size_t(h) * dim + lane, v_at = size_t(h) * v_dim + j;
    float *s0 = s + v_at * dim + lane, *s1 = s0 + dim;
    float c0[PER], c1[PER], qs[PER], ks[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        c0[k] = s0[k * 32];
        c1[k] = two ? s1[k * 32] : 0.0f;
        qs[k] = qn[k_at + k * 32];
        ks[k] = kn[k_at + k * 32];
    }
    const float dth = dt[h], ah = ssm_a[h];
    float v0 = vv[v_at], v1 = two ? vv[v_at + 1] : 0.0f, b = beta[h];
    float decay = sycl::exp(softplus(alpha[h] + dth) * ah);
    for (int st = 0, t = 0, u = 0; st < steps; ++st) {
        const bool last = u == r - 1, more = st + 1 < steps;
        float kx[PER], qx[PER], v0x = 0.0f, v1x = 0.0f, bx = 0.0f, ax = 0.0f;
        if (more) {
            const size_t ns = size_t(st) + 1;
#pragma unroll
            for (int k = 0; k < PER; ++k) kx[k] = kn[ns * k_row + k_at + k * 32];
            v0x = vv[ns * v_row + v_at];
            v1x = two ? vv[ns * v_row + v_at + 1] : 0.0f;
            bx = beta[ns * heads + h];
            if (last) {
#pragma unroll
                for (int k = 0; k < PER; ++k) qx[k] = qn[size_t(t + 1) * k_row + k_at + k * 32];
                ax = alpha[size_t(t + 1) * heads + h];
            }
        }
        if (u == 0) {
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                c0[k] *= decay;
                if constexpr (COLS == 2) c1[k] *= decay;
            }
        }
        sycl::float2 sk(0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            sk[0] = sycl::fma(c0[k], ks[k], sk[0]);
            if constexpr (COLS == 2) sk[1] = sycl::fma(c1[k], ks[k], sk[1]);
        }
        const float g = sigmoid(b), d0 = (v0 - sg_sum(sk[0])) * g;
        float d1 = 0.0f;
        if constexpr (COLS == 2) d1 = (v1 - sg_sum(sk[1])) * g;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            c0[k] = sycl::fma(ks[k], d0, c0[k]);
            if constexpr (COLS == 2) c1[k] = sycl::fma(ks[k], d1, c1[k]);
        }
        if (last) {
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                o0 = sycl::fma(c0[k], qs[k], o0);
                if constexpr (COLS == 2) o1 = sycl::fma(c1[k], qs[k], o1);
            }
            o0 = sg_sum(o0);
            if constexpr (COLS == 2) o1 = sg_sum(o1);
            if (lane == 0) {
                out[size_t(t) * out_row + v_at] = o0;
                if (two) out[size_t(t) * out_row + v_at + 1] = o1;
            }
            if (snap && t < 32 && (snaps & (1u << t))) {
                float* m = snap + size_t(sycl::popcount(snaps & ((1u << t) - 1u))) * snap_stride + v_at * dim + lane;
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    m[k * 32] = c0[k];
                    if (two) m[dim + k * 32] = c1[k];
                }
            }
        }
        if (more) {
#pragma unroll
            for (int k = 0; k < PER; ++k) ks[k] = kx[k];
            v0 = v0x, v1 = v1x, b = bx;
            if (last) {
#pragma unroll
                for (int k = 0; k < PER; ++k) qs[k] = qx[k];
                decay = sycl::exp(softplus(ax + dth) * ah);
                ++t, u = 0;
            } else {
                ++u;
            }
        }
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        s0[k * 32] = c0[k];
        if (two) s1[k * 32] = c1[k];
    }
}
template <int PER>
void gdp_launch(const float* qn, const float* kn, const float* vv, const float* alpha, const float* beta, const float* dt,
                const float* ssm_a, float* s, float* out, int rows, int heads, int dim, int v_dim, int r, void* stream,
                float* snap, size_t snap_stride, unsigned snaps) {
    const int steps = rows * r, pairs = (v_dim + 1) / 2;
    if (steps <= 0) return;
    static const bool one_on = [] {   // STRATA_SYCL_GDP_COLS=2: two columns a sub-group for any batch
        const char* v = std::getenv("STRATA_SYCL_GDP_COLS");
        return !(v && v[0] == '2');
    }();
    if (rows >= 32 && xe2::gdp_batch(q(stream).q, qn, kn, vv, alpha, beta, dt, ssm_a, s, out, rows, heads, dim, v_dim, r, snap,
                                     snap_stride, snaps))
        return;
    if (one_on && rows >= 32) {
        launch(stream, grid(unsigned(heads * v_dim), 1, 1, 32), [=](const sycl::nd_item<3>& it) {
            const Cu c{it};
            gdp_columns<PER, 1>(c.bx() / v_dim, c.bx() % v_dim, c.tx(), qn, kn, vv, alpha, beta, dt, ssm_a, s, out, steps, heads,
                                dim, v_dim, r, snap, snap_stride, snaps, size_t(heads) * v_dim);
        });
        return;
    }
    launch(stream, grid(unsigned(heads * pairs), 1, 1, 32), [=](const sycl::nd_item<3>& it) {
        const Cu c{it};
        gdp_columns<PER>(c.bx() / pairs, (c.bx() % pairs) * 2, c.tx(), qn, kn, vv, alpha, beta, dt, ssm_a, s, out, steps, heads,
                         dim, v_dim, r, snap, snap_stride, snaps, size_t(heads) * v_dim);
    });
}
}  // namespace

void gdp_recurrence(const float* q_norm, const float* k_norm, const float* v_conv, const float* alpha, const float* beta,
                    const float* dt_bias, const float* ssm_a, float* state, float* out, int rows, int heads, int dim,
                    int v_dim, int r, float, void* stream, float* snap, size_t snap_stride, unsigned snaps) {
    auto go = [&](auto per) {
        gdp_launch<decltype(per)::value>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads,
                                         dim, v_dim, r, stream, snap, snap_stride, snaps);
    };
    if (dim == 32) go(std::integral_constant<int, 1>{});
    else if (dim == 64) go(std::integral_constant<int, 2>{});
    else if (dim == 128) go(std::integral_constant<int, 4>{});
    else if (dim == 256) go(std::integral_constant<int, 8>{});
    else throw std::runtime_error("nemochonk gdp_recurrence: unsupported state dim " + std::to_string(dim));
}

namespace {
// gdp_gate_norm_q8() of output row b, head h, whose recurrence outputs are at o; the 32 lanes together
template <bool HALF = false>
inline void gate_norm_head(const float* o, const float* gate, const float* ssm_norm, float* y, void* y_q8, int b, int h,
                           int v_dim, float eps, int lane) {
    const size_t base = size_t(b) * v_dim;
    const float* nw = ssm_norm + size_t(h) * v_dim;
    float v = 0.0f;
    for (int i = lane; i < v_dim; i += 32) {
        const float a = o[i] * silu(gate[base + i]);
        v += a * a;
    }
    const float inv = 1.0f / sycl::sqrt(sg_sum(v) / float(v_dim) + eps);
    for (int i = lane; i < v_dim; i += 32) {
        const float val = o[i] * silu(gate[base + i]) * inv * nw[i];
        if (y) y[base + i] = val;
        if (y_q8) put_rounded<HALF>(val, base + i, y_q8);
    }
}
}  // namespace
void gdp_gate_norm_q8(const float* o, const float* gate, const float* ssm_norm, float* y, void* y_q8, int rows, int heads,
                      int v_dim, float eps, void* stream) {
    if (rows <= 0 || heads <= 0) return;
    // a sub-group a head: v_dim / 32 values a lane
    launch(stream, grid(unsigned(rows) * unsigned(heads), 1, 1, 32), [=](const sycl::nd_item<3>& it) {
        const Cu c{it};
        gate_norm_head(o + size_t(c.bx()) * v_dim, gate, ssm_norm, y, y_q8, c.bx(), c.bx() % heads, v_dim, eps, c.tx());
    });
}
void gdp_gate_norm_half(const float* o, const float* gate, const float* ssm_norm, void* xq, int rows, int heads, int v_dim, float eps,
                        void* stream) {
    if (rows <= 0 || heads <= 0) return;
    void* const yh = halves_in(xq, rows, heads * v_dim);
    launch(stream, grid(unsigned(rows) * unsigned(heads), 1, 1, 32), [=](const sycl::nd_item<3>& it) {
        const Cu c{it};
        gate_norm_head<true>(o + size_t(c.bx()) * v_dim, gate, ssm_norm, nullptr, yh, c.bx(), c.bx() % heads, v_dim, eps, c.tx());
    });
}
bool gdp_conv_norm_batch(const float* q_in, const float* k_in, const float* v_in, float* state, const float* w, float* out, int q_rows,
                         int k_rows, int width, int v_channels, int rows, float eps, float q_scale, float k_scale, void* stream) {
    return width == 128 && xe2::conv_norm_batch(q(stream).q, q_in, k_in, v_in, state, w, out, q_rows * width, k_rows * width, v_channels,
                                                rows, eps, q_scale, k_scale);
}
// gdp_recurrence() and gdp_gate_norm_q8() of up to 4 tokens in one launch, their bits: a work-group a head, whose sub-groups
// leave their columns' outputs in local memory for the first of them, one a token.  False: not this shape, nothing launched.
bool gdp_recurrence_gate_q8(const float* q_norm, const float* k_norm, const float* v_conv, const float* alpha,
                            const float* beta, const float* dt_bias, const float* ssm_a, float* state, const float* gate,
                            const float* ssm_norm, float* y, void* y_q8, int heads, int dim, int v_dim, int r, float eps,
                            void* stream, int rows, float* snap, size_t snap_stride, unsigned snaps) {
    if (heads <= 0 || rows < 1 || rows > 4 || v_dim < 2 * rows || v_dim % 32 || v_dim > 64 || (dim != 128 && dim != 64)) return false;
    auto go = [&](auto per, auto one) {   // one token that leaves no snapshot has a kernel of its own
        constexpr int PER = decltype(per)::value;
        constexpr bool ONE = decltype(one)::value;
        with_local(stream, grid(unsigned(heads), 1, 1, unsigned(v_dim / 2 * 32)), size_t(v_dim) * rows, [=](const sycl::nd_item<3>& it, float* o) {
            const Cu c{it};
            const int h = c.bx(), lane = c.tx() & 31, sg = c.tx() >> 5;
            gdp_columns<PER>(h, sg * 2, lane, q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, o - size_t(h) * v_dim, ONE ? r : rows * r,
                             heads, dim, v_dim, r, ONE ? nullptr : snap, ONE ? 0 : snap_stride, ONE ? 0u : snaps, size_t(v_dim));
            sync_block(it);
            if constexpr (ONE) {
                if (sg == 0) gate_norm_head(o, gate, ssm_norm, y, y_q8, h, h, v_dim, eps, lane);
            } else if (sg < rows) {
                gate_norm_head(o + size_t(sg) * v_dim, gate, ssm_norm, y, y_q8, sg * heads + h, h, v_dim, eps, lane);
            }
        });
    };
    const auto both = [&](auto per) {
        if (rows == 1 && !snap) go(per, std::true_type{});
        else go(per, std::false_type{});
    };
    if (dim == 128) both(std::integral_constant<int, 4>{});
    else both(std::integral_constant<int, 2>{});
    return true;
}
void gdp_gate_norm(const float* o, const float* gate, const float* ssm_norm, float* y, int rows, int heads, int v_dim,
                   float eps, void* stream) {
    gdp_gate_norm_q8(o, gate, ssm_norm, y, nullptr, rows, heads, v_dim, eps, stream);
}

// ---- the experts' epilogue and the router of a decoded token

namespace {
struct Weights { float w[16]; };
Weights weights_of(const float* weights, int nc, const char* what) {
    if (nc > 16) throw std::runtime_error(std::string("nemochonk ") + what + ": more than 16 experts");
    Weights w{};
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    return w;
}
// value d of the experts' weighted sum
inline float combine(const float* gpu_out, const Weights& w, int nc, const float* cpu_out, int latent, int d) {
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j)
        if (j < nc) acc += w.w[j] * gpu_out[size_t(j) * latent + d];
    return cpu_out ? acc + cpu_out[d] : acc;
}
// lane's part of a Q8_0 row times a Q8_1 vector: 8 codes of block b, for b = lane / 4, + 8, ...
template <class X> inline float q8_row_dot(const Q80* w, X x, int nb, int lane) {
    const int k = 8 * (lane & 3);
    float acc = 0.0f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const auto* p = reinterpret_cast<const uint16_t*>(w[b].qs + k);   // blocks of 34 bytes: 2-byte aligned
        const int w0 = int(uint32_t(p[0]) | uint32_t(p[1]) << 16), w1 = int(uint32_t(p[2]) | uint32_t(p[3]) << 16);
        const auto* xi = reinterpret_cast<const int*>(x[b].qs + k);
        acc += float(w[b].d) * float(x[b].ds[0]) * float(dot4(w0, xi[0]) + dot4(w1, xi[1]));
    }
    return acc;
}
void moe_combine(const float* gpu_out, const float* weights, int nc, const float* cpu_out, const float* norm_w, float* out,
                 void* out_q8, int latent, float eps, void* stream, const char* what) {
    if (latent <= 0) return;
    const Weights w = weights_of(weights, nc, what);
    with_local(stream, grid(1, 1, 1, 256), size_t(latent), [=](const sycl::nd_item<3>& it, float* sx) {
        const Cu c{it};
        float ss = 0.0f;
        for (int d = c.tx(); d < latent; d += c.dx()) {
            sx[d] = combine(gpu_out, w, nc, cpu_out, latent, d);
            ss += sx[d] * sx[d];
        }
        const float k = 1.0f / sycl::sqrt(wg_sum(ss, it) / float(latent) + eps);
        for (int d = c.tx(); d < latent; d += c.dx()) {
            const float v = sx[d] * k * norm_w[d];
            if (out) out[d] = v;
            if (out_q8) q81_store(v, size_t(d), out_q8);
        }
    });
}
}  // namespace

void decode_moe_combine_norm_q8(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                const float* norm_w, void* out_q8, int latent, float eps, void* stream) {
    moe_combine(gpu_out, weights, nc, cpu_out, norm_w, nullptr, out_q8, latent, eps, stream, "decode_moe_combine_norm_q8");
}
void decode_moe_combine_norm(const float* gpu_out, const float* weights, int nc, const float* cpu_out, const float* norm_w,
                             float* out, int latent, float eps, void* stream) {
    moe_combine(gpu_out, weights, nc, cpu_out, norm_w, out, nullptr, latent, eps, stream, "decode_moe_combine_norm");
}

bool decode_moe_combine_latent_hc3(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                   const float* norm_w, const void* latent_up_w, float* r, const float* fo, const float* mix,
                                   const float* wmix, void*, int n_embd, int latent, float eps, void* stream) {
    if (n_embd <= 0 || latent <= 0 || latent > 1024 || latent % 32 || n_embd % 32 || nc > 16) return false;
    if (!gpu_out || !weights || !norm_w || !latent_up_w || !r || !fo || !mix || !wmix) return false;
    const Weights w = weights_of(weights, nc, "decode_moe_combine_latent_hc3");
    const auto* lw = static_cast<const Q80*>(latent_up_w);
    const int nb = latent / 32, groups = std::min(64, std::max(1, n_embd / 32)), per = (n_embd + groups - 1) / groups;
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lx(sycl::range<1>(size_t(latent)), h);
        sycl::local_accessor<Q81, 1> lq(sycl::range<1>(size_t(nb)), h);
        h.parallel_for(grid(groups, 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu c{it};
            float* sx = lx.get_multi_ptr<sycl::access::decorated::no>().get();
            Q81* sq = lq.get_multi_ptr<sycl::access::decorated::no>().get();
            float ss = 0.0f;
            for (int d = c.tx(); d < latent; d += c.dx()) {
                sx[d] = combine(gpu_out, w, nc, cpu_out, latent, d);
                ss += sx[d] * sx[d];
            }
            const float k = 1.0f / sycl::sqrt(wg_sum(ss, it) / float(latent) + eps);
            for (int d = c.tx(); d < latent; d += c.dx()) q81_store(sx[d] * k * norm_w[d], size_t(d), sq);
            sync_block(it);
            const int lane = c.tx() & 31, sgs = c.dx() / 32, r0 = c.bx() * per, r1 = std::min(n_embd, r0 + per);
            for (int row = r0 + c.tx() / 32; row < r1; row += sgs) {
                const float up = sg_sum(q8_row_dot(lw + size_t(row) * nb, sq, nb, lane));
                if (lane == 0) write3(r + row, mix, wmix, fo[row] + up, size_t(n_embd));
            }
        });
    });
    return true;
}

bool decode_router_latent(const void* gate_f32, const void* latent_q8, const float* shortcut, const void* shortcut_q8,
                          float* out, int n_embd, int n_expert, int latent, void* stream, float* host_out, void* latent_xq) {
    if (!gate_f32 || !latent_q8 || !shortcut || !shortcut_q8 || !out || n_embd <= 0 || n_embd % 128 || n_expert <= 0 ||
        latent <= 0)
        return false;
    // latent_xq: a work-group of 32 rows leaves them in local memory and its first sub-group rounds them
    if (latent_xq && (n_expert % 32 || latent % 32)) return false;
    const int per = latent_xq ? 32 : 1;
    const auto* gate = static_cast<const float*>(gate_f32);
    const auto* lw = static_cast<const Q80*>(latent_q8);
    const auto* xq = static_cast<const Q81*>(shortcut_q8);
    with_local(stream, grid(unsigned((n_expert + latent) / per), 1, 1, unsigned(32 * per)), 32, [=](const sycl::nd_item<3>& it, float* v) {
        const Cu c{it};
        const int row = c.bx() * per + (c.tx() >> 5), lane = c.tx() & 31;
        float acc = 0.0f;
        if (row < n_expert) {
            const float* wr = gate + size_t(row) * n_embd;
            for (int i = lane * 4; i < n_embd; i += 128) {
                const auto a = *reinterpret_cast<const sycl::float4*>(wr + i);
                const auto x = *reinterpret_cast<const sycl::float4*>(shortcut + i);
                acc += a[0] * x[0] + a[1] * x[1] + a[2] * x[2] + a[3] * x[3];
            }
        } else {
            acc = q8_row_dot(lw + size_t(row - n_expert) * (n_embd / 32), xq, n_embd / 32, lane);
        }
        acc = sg_sum(acc);
        if (lane == 0) {
            out[row] = acc;
            if (host_out) host_out[row] = acc;
            if (latent_xq) v[row & 31] = acc;
        }
        if (!latent_xq || c.bx() * per < n_expert) return;
        sync_block(it);
        if (c.tx() < 32) q81_store(v[lane], size_t(c.bx() * per - n_expert) + lane, latent_xq);
    });
    return true;
}

// ---- attention

void store_f16_3_decode(const float* k, const float* v, const float* idx_k, uint16_t* k_cache, uint16_t* v_cache,
                        uint16_t* idx_keys, int kv_dim, int idx_dim, int64_t pos, void* stream) {
    const int total = 2 * kv_dim + idx_dim;
    if (total <= 0) return;
    q(stream).parallel_for(sycl::range<1>(size_t(total)), [=](sycl::id<1> id) {
        const int i = int(id[0]);
        if (i < kv_dim) k_cache[size_t(pos) * kv_dim + i] = float_to_half(k[i]);
        else if (i < 2 * kv_dim) v_cache[size_t(pos) * kv_dim + i - kv_dim] = float_to_half(v[i - kv_dim]);
        else idx_keys[size_t(pos) * idx_dim + i - 2 * kv_dim] = float_to_half(idx_k[i - 2 * kv_dim]);
    });
}

void layer_norm_q8_decode(const float* x, const float* w, const float* b, float* y, void* y_q8, int n, float eps,
                          void* stream) {
    if (n <= 0) return;
    layer_norm(x, w, b, y, n, 1, eps, stream);
    kernels::native_quantize_q8_1(y, y_q8, n, 1, stream);
}

void idx_score_f16(const float* qx, const float* w, const uint16_t* keys, float* score, int score_stride, int dim,
                   int n_head, int64_t pos, int rows, float wscale, void* stream) {
    if (rows <= 0 || pos + rows <= 0) return;
    // a sub-group a (token, key): dim / 32 values a lane and head
    q(stream).parallel_for(sycl::nd_range<2>({size_t(rows), size_t(pos + rows) * 32}, {1, 32}),
                           [=](sycl::nd_item<2> it) STRATA_SG32 {
        const size_t tok = it.get_group(0), p = it.get_group(1);
        const int lane = int(it.get_local_id(1));
        if (int64_t(p) > pos + int64_t(tok)) return;
        const auto* k = reinterpret_cast<const sycl::half*>(keys) + p * dim;
        float s = 0.0f;
        for (int h = 0; h < n_head; ++h) {
            const float* qr = qx + (tok * n_head + h) * dim;
            float d = 0.0f;
            for (int j = lane; j < dim; j += 32) d += qr[j] * float(k[j]);
            s += sycl::fmax(sg_sum(d), 0.0f) * w[tok * n_head + h] * wscale;
        }
        if (lane == 0) score[tok * score_stride + p] = s;
    });
}

// A sub-group scores 32 keys, a key a lane, for one token: the lanes read their key's 128 halves 8 at a time and take
// the token's four heads against them, so a key is read once for the four and no sum crosses lanes.
void idx_score4(const float* qx, const float* w, const uint16_t* keys, float* score, int score_stride, int rows,
                int64_t pos, float wscale, void* stream) {
    if (rows <= 0 || pos + rows <= 0) return;
    if (xe2::idx_score(q(stream).q, qx, w, keys, score, score_stride, rows, (long long) pos, wscale)) return;
    const size_t tiles = size_t(pos + rows + 31) / 32;
    q(stream).parallel_for(sycl::nd_range<2>({size_t(rows), tiles * 32}, {1, 32}), [=](sycl::nd_item<2> it) STRATA_SG32 {
        const size_t tok = it.get_group(0), p = it.get_global_id(1);
        const bool mine = int64_t(p) <= pos + int64_t(tok);
        const auto* k = reinterpret_cast<const sycl::vec<sycl::half, 8>*>(keys + (mine ? p : 0) * 128);
        const float* qr = qx + tok * 512;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < 16; ++j) {
            const auto kv = k[j].template convert<float>();
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const auto qv = *reinterpret_cast<const sycl::float8*>(qr + h * 128 + j * 8);   // the same for every lane
#pragma unroll
                for (int i = 0; i < 8; ++i) d[h] = sycl::fma(qv[i], kv[i], d[h]);
            }
        }
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) s += sycl::fmax(d[h], 0.0f) * w[tok * 4 + h] * wscale;
        if (mine) score[tok * score_stride + p] = s;
    });
}

void idx_topk(const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top, int64_t pos, int rows,
              void* stream) {
    if (rows <= 0) return;
    if (xe2::idx_topk(q(stream).q, score, score_stride, sel, sel_stride, n_top, (long long) pos, rows)) return;
    constexpr int T = 512, SG = T / 32;
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> lh(sycl::range<1>(SG * 256), h);
        h.parallel_for(grid(rows, 1, 1, T), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu c{it};
            const auto wg = it.get_group();
            const int tid = c.tx(), n = int(pos + c.bx() + 1);   // the keys this token sees
            const float* s = score + size_t(c.bx()) * score_stride;
            int32_t* out = sel + size_t(c.bx()) * sel_stride;
            int* hist = lh.get_multi_ptr<sycl::access::decorated::no>().get();
            // a score as an integer of the same order, -0 as +0
            auto key = [&](int i) {
                const uint32_t b = sycl::bit_cast<uint32_t>(s[i] + 0.0f);
                return b & 0x80000000u ? ~b : b | 0x80000000u;
            };
            if (n <= n_top) {
                for (int i = tid; i < n_top; i += T) out[i] = i < n ? i : -1;
                return;
            }
            // the n_top-th highest key, a byte at a time: a sub-group counts in its own 256 bins
            uint32_t cut = 0, mask = 0;
            int want = n_top;
            int* mine = hist + (tid / 32) * 256;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int d = tid & 31; d < 256; d += 32) mine[d] = 0;
                sync_block(it);
                for (int i = tid; i < n; i += T) {
                    const uint32_t k = key(i);
                    if ((k & mask) == cut)
                        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(mine[(k >> shift) & 255]) += 1;
                }
                sync_block(it);
                // bin 255 - tid, and how many keys lie in the bins above it
                int cnt = 0;
                if (tid < 256)
                    for (int g = 0; g < SG; ++g) cnt += hist[g * 256 + 255 - tid];
                const int above = sycl::exclusive_scan_over_group(wg, cnt, sycl::plus<int>());
                const bool hit = tid < 256 && above < want && above + cnt >= want;
                const int at = sycl::reduce_over_group(wg, hit ? tid : -1, sycl::maximum<int>());
                want -= sycl::reduce_over_group(wg, hit ? above : 0, sycl::plus<int>());
                cut |= uint32_t(255 - at) << shift;
                mask |= 255u << shift;
            }
            // the keys above the cut, and the first `want` on it, in the order of their positions
            const int per = (n + T - 1) / T, lo = std::min(tid * per, n), hi = std::min(lo + per, n);
            int g = 0, e = 0;
            for (int i = lo; i < hi; ++i) {
                const uint32_t k = key(i);
                g += k > cut;
                e += k == cut;
            }
            const int e0 = sycl::exclusive_scan_over_group(wg, e, sycl::plus<int>());
            const int take = std::max(0, std::min(e, want - e0));
            int at = sycl::exclusive_scan_over_group(wg, g + take, sycl::plus<int>());
            int left = take;
            for (int i = lo; i < hi; ++i) {
                const uint32_t k = key(i);
                if (k > cut || (k == cut && left-- > 0)) out[at++] = i;
            }
        });
    });
}

namespace {
struct AttArgs {
    const float* q;
    const sycl::half *k, *v;
    const int32_t* sel;
    int sel_stride, dim;
    float scale;
};
// One (row, head) over the keys kk = lo .. hi - 1 (of sel's row, or the positions themselves): the running maximum, the
// sum of the weights and the weighted values, a lane 8 values of the 256 (dim / 32 in general).
template <int PER>
inline void attend_range(const AttArgs& a, const float* qrow, const int32_t* srow, int64_t at, int64_t lo, int64_t hi, int lane,
                         float& m, float& l, float* acc) {
    using HV = sycl::vec<sycl::half, PER>;
    using FV = sycl::vec<float, PER>;
    const FV qv = *reinterpret_cast<const FV*>(qrow + lane * PER);
    FV ac(0.0f);
    m = -INFINITY, l = 0.0f;
    for (int64_t kk = lo; kk < hi; kk += 2) {
        int64_t k0 = srow ? srow[kk] : kk, k1 = kk + 1 < hi ? (srow ? int64_t(srow[kk + 1]) : kk + 1) : -1;
        const bool ok0 = k0 >= 0 && k0 <= at, ok1 = k1 >= 0 && k1 <= at;
        if (!ok0 && !ok1) continue;
        if (!ok0) k0 = k1;
        if (!ok1) k1 = k0;
        const FV x0 = reinterpret_cast<const HV*>(a.k + size_t(k0) * a.dim)[lane].template convert<float>();
        const FV x1 = reinterpret_cast<const HV*>(a.k + size_t(k1) * a.dim)[lane].template convert<float>();
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < PER; ++j) d0 = sycl::fma(qv[j], x0[j], d0), d1 = sycl::fma(qv[j], x1[j], d1);
        d0 = ok0 ? sg_sum(d0) * a.scale : -INFINITY;
        d1 = ok1 ? sg_sum(d1) * a.scale : -INFINITY;
        const float mn = sycl::fmax(m, sycl::fmax(d0, d1));
        const float keep = m == -INFINITY ? 0.0f : sycl::native::exp(m - mn);
        const float p0 = ok0 ? sycl::native::exp(d0 - mn) : 0.0f, p1 = ok1 ? sycl::native::exp(d1 - mn) : 0.0f;
        l = l * keep + p0 + p1;
        m = mn;
        const FV v0 = reinterpret_cast<const HV*>(a.v + size_t(k0) * a.dim)[lane].template convert<float>();
        const FV v1 = reinterpret_cast<const HV*>(a.v + size_t(k1) * a.dim)[lane].template convert<float>();
        ac = ac * keep + v0 * p0 + v1 * p1;
    }
#pragma unroll
    for (int j = 0; j < PER; ++j) acc[j] = ac[j];
}

// rows x heads x splits sub-groups; with one split the result is written, else the parts of a head are joined in the
// work-group (a sub-group a split)
template <int PER>
void attend_launch(const AttArgs a, int top_k, int dense_rows, int64_t pos, int rows, int n_head, float* out, int splits,
                   void* stream) {
    const int dim = a.dim;
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lm(sycl::range<1>(size_t(splits) * 2), h);
        sycl::local_accessor<float, 1> lv(sycl::range<1>(splits > 1 ? size_t(splits) * dim : 1), h);
        h.parallel_for(grid(unsigned(rows * n_head), 1, 1, unsigned(splits) * 32), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu c{it};
            const int t = c.bx() / n_head, h0 = c.bx() % n_head, lane = c.tx() & 31, sp = c.tx() / 32;
            const bool dense = t < dense_rows;
            const int64_t at = pos + t, n_keys = dense ? at + 1 : top_k;
            const int64_t per = splits > 1 ? (n_keys + splits - 1) / splits : n_keys;
            const size_t row = size_t(c.bx()) * dim;
            float m, l, acc[PER];
            attend_range<PER>(a, a.q + row, dense ? nullptr : a.sel + size_t(t) * a.sel_stride, at,
                              std::min(int64_t(sp) * per, n_keys), std::min(int64_t(sp + 1) * per, n_keys), lane, m, l, acc);
            if (splits > 1) {
                if (lane == 0) lm[sp] = m, lm[splits + sp] = l;
#pragma unroll
                for (int j = 0; j < PER; ++j) lv[size_t(sp) * dim + lane * PER + j] = acc[j];
                sync_block(it);
                if (sp != 0) return;
                float mx = -INFINITY;
                for (int s = 0; s < splits; ++s) mx = sycl::fmax(mx, float(lm[s]));
                l = 0.0f;
#pragma unroll
                for (int j = 0; j < PER; ++j) acc[j] = 0.0f;
                for (int s = 0; s < splits; ++s) {
                    const float ms = lm[s], w = ms == -INFINITY ? 0.0f : sycl::native::exp(ms - mx);
                    l += w * lm[splits + s];
#pragma unroll
                    for (int j = 0; j < PER; ++j) acc[j] += w * lv[size_t(s) * dim + lane * PER + j];
                }
            }
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) out[row + lane * PER + j] = acc[j] * inv;
        });
    });
}
}  // namespace

void attend(const float* qx, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* sel, int sel_stride, int top_k,
            int dense_rows, int64_t pos, int rows, int n_head, int head_dim, float scale, float* out, float*, void* stream) {
    if (rows <= 0) return;
    if (rows >= 32 && strata::poly::xe2::sel_batch(q(stream).q, qx, k_cache, v_cache, sel, sel_stride, top_k, dense_rows, pos, rows, n_head,
                                              head_dim, scale, out))
        return;
    const AttArgs a{qx, reinterpret_cast<const sycl::half*>(k_cache), reinterpret_cast<const sycl::half*>(v_cache), sel,
                    sel_stride, head_dim, scale};
    // a decoded token: its keys in up to 32 parts of 64 or more
    const int64_t n_keys = dense_rows > 0 ? pos + 1 : top_k;
    const int splits = rows == 1 ? int(std::clamp<int64_t>((n_keys + 63) / 64, 1, 32)) : 1;
    if (head_dim == 256) attend_launch<8>(a, top_k, dense_rows, pos, rows, n_head, out, splits, stream);
    else if (head_dim == 128) attend_launch<4>(a, top_k, dense_rows, pos, rows, n_head, out, splits, stream);
    else if (head_dim == 64) attend_launch<2>(a, top_k, dense_rows, pos, rows, n_head, out, splits, stream);
    else if (head_dim == 32) attend_launch<1>(a, top_k, dense_rows, pos, rows, n_head, out, splits, stream);
    else throw std::runtime_error("nemochonk attend: head_dim is not 32, 64, 128 or 256");
}

// ---- a prompt batch's experts: the rows as halves, what Mmq::mul_at() reads, or in the order of xe2::mxfp4_grouped()

namespace {
// value(r, i) of rows x K into xq as xe2::mxfp4_grouped() reads it
template <class V> void prompt_halves(int rows, int K, void* xq, void* stream, V value) {
    auto* y = static_cast<sycl::half*>(xq);
    q(stream).parallel_for(sycl::range<1>(size_t(rows) * K), [=](sycl::id<1> id) {
        const size_t at = id[0], i = at % K;
        y[at] = sycl::half(sycl::clamp(value(at / K, i / 32 * 32 + kernels::xe2::prompt_place(i % 32)), -kHalfMax, kHalfMax));
    });
}
}  // namespace

void i8_quantize_q8(const float* x, const int32_t* ids, long long ld, int rows, int K, void* xq, void* stream) {
    const bool placed = rows > 0 && kernels::xe2::prompt_rows(q(stream).q, K, xq);
    if (placed && kernels::xe2::prompt_place_rows(q(stream).q, x, ids, ld, rows, K, xq)) return;
    if (placed)
        return prompt_halves(rows, K, xq, stream, [=](size_t r, size_t i) { return x[(ids ? size_t(ids[r]) : r) * ld + i]; });
    Mmq::quantize(x, ids, xq, 39, K, ld, rows, stream);
}

void sqrelu_i8_quantize_q8(const float* x, int rows, int K, void* xq, float limit, void* stream) {
    if (rows <= 0) return;
    if (kernels::xe2::prompt_rows(q(stream).q, K, xq))
        return prompt_halves(rows, K, xq, stream, [=](size_t r, size_t i) { return sqrelu(x[r * K + i], limit); });
    auto* y = reinterpret_cast<sycl::half*>(static_cast<uint8_t*>(xq) + mmq_halves_at(rows, K));
    q(stream).parallel_for(sycl::range<1>(size_t(rows) * K),
                           [=](sycl::id<1> i) { y[i] = sycl::half(sycl::fmin(sqrelu(x[i], limit), kHalfMax)); });
}

void gqa_reduce(const float* delta, const int32_t* tok_off, const int32_t* idx, const float* w, int n_tokens, int latent,
                float* out, void* stream) {
    if (n_tokens <= 0 || kernels::xe2::prompt_reduce(q(stream).q, delta, tok_off, idx, w, n_tokens, latent, out)) return;
    q(stream).parallel_for(sycl::range<2>(size_t(n_tokens), size_t(latent)), [=](sycl::id<2> id) {
        const int b = tok_off[id[0]], e = tok_off[id[0] + 1];
        if (b >= e) return;
        float s = 0.0f;
        for (int i = b; i < e; ++i) s += w[i] * delta[size_t(idx[i]) * latent + id[1]];
        out[id[0] * latent + id[1]] += s;
    });
}

}  // namespace nemochonk
}  // namespace strata::poly

namespace strata::kernels {

// The grouped products over Mmq's XMX kernel.  xq is Mmq::quantize()'s (Mmq::q8_bytes() bytes), not the 5/4 byte a
// value that CUDA's takes.
bool gemm_iq_i8_takes(int ty, int K) { return poly::Mmq::fits(ty, 256, K); }

bool gemm_iq_i8_grouped(int ty, const void* W, size_t mat_bytes, int n_out, int K, const void* xq, int64_t total_rows,
                        const int32_t* bounds, int n_mats, int max_rows, const int32_t* ids, float* Y, int64_t ldy,
                        void* stream, const int32_t* from, const int64_t* at) {
    if (from || !poly::Mmq::fits(ty, n_out, K)) return false;
    if (xe2::prompt_rows(sycl_dev::q(stream).q, K, xq)) {   // as the rows' writers asked: xq holds its halves
        if (ty != 39 || !at || ids || n_out % 32) return false;
        xe2::mxfp4_grouped(sycl_dev::q(stream).q, W, at, n_out, K, n_mats, xq, bounds, total_rows, max_rows, Y, ldy);
        return true;
    }
    poly::Mmq m;
    if (at) m.mul_at(W, at, ty, n_out, K, n_mats, xq, bounds, ids, total_rows, max_rows, Y, ldy, stream);
    else m.mul(W, ty, n_out, K, mat_bytes, n_mats, xq, bounds, ids, total_rows, max_rows, Y, ldy, stream);
    return true;
}

bool gemm_iq_i8_grouped_sqrelu(int ty, const void* W, int n_out, int K, const void* xq, int64_t total_rows, const int32_t* bounds,
                               int n_mats, int max_rows, void* xq_out, float limit, void* stream, const int64_t* at) {
    sycl::queue& sq = sycl_dev::q(stream).q;
    if (ty != 39 || !at || n_out % 32 || !xe2::prompt_rows(sq, K, xq) || !xe2::prompt_rows(sq, n_out, xq_out)) return false;
    xe2::mxfp4_grouped(sq, W, at, n_out, K, n_mats, xq, bounds, total_rows, max_rows, nullptr, n_out, xq_out, limit);
    return true;
}

}  // namespace strata::kernels
