// engine/sycl/src/poly/mmvq_xe2.cpp - a decoded token's Q8_0, MXFP4, Q2_K, Q3_K and Q6_K products on Battlemage,
// in ESIMD.
//
// mmvq.cpp's kernels gather a few bytes a lane, and reach 330 to 420 GB/s on an Arc Pro B70; loads of 512 bytes reach
// 560 to 590.  Here a hardware thread holds the input in registers and reads its weight rows with such loads, in the
// file's own layout: 32 blocks of 34 bytes of Q8_0, an MXFP4 row of 4096 (128 of 17 bytes) and
// eight MXFP4 rows of 768 are whole cache lines.  The blocks are taken apart by register moves.
// The sums are mmvq.cpp's: element l % 16 of acc[l / 16] is lane l of its sub-group of 32, the blocks come in the same
// order and warp_sum()'s tree follows, so the bits are the same.  Built with -fp-model=precise: else the compiler
// reorders the additions of the unrolled loops (poly_tests/nemochonk_test.cpp).
#include "mmvq_xe2.hpp"

#include "xe.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <cstdlib>
#include <utility>

namespace strata::kernels::xe2 {
namespace {
namespace es = sycl::ext::intel::esimd;
using es::simd;
#define XE_AI __attribute__((always_inline))
constexpr int WG = 16;   // threads a work-group

template <class F, int... I> XE_AI inline void unroll_(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F> XE_AI inline void unroll(F&& f) { unroll_(f, std::make_integer_sequence<int, N>{}); }

// N dwords at a dword-aligned address in the largest loads there are
template <int N, int MOST = 128, int AT = 0, int M> XE_AI inline void load_dwords(const int* p, simd<int, M>& to) {
    if constexpr (AT < N) {
        constexpr int left = N - AT, n = left >= 128 && MOST >= 128 ? 128 : left >= 64 ? 64 : left >= 32 ? 32 : left >= 16 ? 16 : left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
        // loads of more than 64 dwords need an address that is a multiple of 8
        constexpr int k = n == 128 ? 8 : 4;
        to.template select<n, 1>(AT) = es::block_load<int, n>(p + AT, es::properties{es::alignment<k>});
        load_dwords<N, MOST, AT + n>(p, to);
    }
}

XE_AI inline float tree_sum(simd<float, 16> a, simd<float, 16> b) {   // warp_sum()
    simd<float, 16> v = a + b;
    simd<float, 8> v8 = v.select<8, 1>(0) + v.select<8, 1>(8);
    simd<float, 4> v4 = v8.select<4, 1>(0) + v8.select<4, 1>(4);
    simd<float, 2> v2 = v4.select<2, 1>(0) + v4.select<2, 1>(2);
    const float lo = v2[0], hi = v2[1];
    return lo + hi;
}
// a b + c rounded once, as the compiler makes of mmvq.cpp's `acc += dot()`
XE_AI inline simd<float, 16> fmadd(simd<float, 16> a, simd<float, 16> b, simd<float, 16> c) {
    return sycl::ext::intel::experimental::esimd::fma(a, b, c);
}
// four blocks' scales, four lanes each
XE_AI inline simd<float, 16> by4(simd<float, 4> d) { return d.replicate_vs_w_hs<4, 1, 4, 0>(0); }

// ---- Q8_0
constexpr int kMany = 8;
struct Q8Args {
    const uint8_t* w[kMany];
    const uint8_t* x[kMany];
    float* y[kMany];
    int t0[kMany + 1];   // the matrices' first threads
    int count;
};
// Rows of NB blocks, ROWS a thread, whose inputs are taken PB blocks at a time (all of them, or as many as the
// registers hold).  32 blocks are 17 registers, a load; rows of 80 blocks and the like are read as pairs of rows, so
// that a load begins with a cache line and ends with one.
template <int NB, int PB, int ROWS> struct Q8Kernel {
    static constexpr int ROW = NB * 34, RG = PB % 32 == 0 || ROWS == 1 ? 1 : 2;
    static_assert(NB % PB == 0 && PB % 16 == 0 && ROWS % RG == 0 && (PB == NB || PB % 32 == 0));
    Q8Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        const int t = int(it.get_global_id(0));
        if (t >= a.t0[a.count]) return;
        int m = 0;
        while (t >= a.t0[m + 1]) ++m;
        const int r0 = (t - a.t0[m]) * ROWS;
        const int* xp = reinterpret_cast<const int*>(a.x[m]);
        simd<float, 16> a0[ROWS], a1[ROWS];
        unroll<ROWS>([&](auto r) XE_AI { a0[r] = 0.0f, a1[r] = 0.0f; });
        for (int b0 = 0; b0 < NB; b0 += PB) {
            simd<int, 32> x[PB / 4];     // four blocks' values
            simd<float, PB> xd;
            unroll<PB / 16>([&](auto p) XE_AI {
                simd<int, 16 * 9> raw;
                load_dwords<16 * 9>(xp + 9 * b0 + 16 * 9 * p, raw);
                unroll<16>([&](auto b) XE_AI {
                    constexpr int at = 16 * decltype(p)::value + decltype(b)::value;
                    x[at / 4].template select<8, 1>(8 * (at % 4)) = raw.template select<8, 1>(9 * b + 1);
                });
                simd<sycl::half, 16> h = raw.template bit_cast_view<sycl::half>().template select<16, 18>(0);
                xd.template select<16, 1>(16 * p) = h;
            });
            unroll<ROWS / RG>([&](auto g) XE_AI {
                const uint8_t* wr = a.w[m] + size_t(r0 + RG * g) * ROW + 34 * b0;
                unroll<(RG * PB + 31) / 32>([&](auto p) XE_AI {
                    constexpr int G = decltype(g)::value, P = decltype(p)::value;
                    constexpr int n = RG * PB - 32 * P < 32 ? RG * PB - 32 * P : 32;   // the load's blocks
                    simd<int, n * 34 / 4> raw;
                    load_dwords<n * 34 / 4>(reinterpret_cast<const int*>(wr + 32 * 34 * P), raw);
                    auto rw = raw.template bit_cast_view<short>();
                    simd<sycl::half, n> wh = raw.template bit_cast_view<sycl::half>().template select<n, 17>(0);
                    simd<float, n> wd = wh;
                    unroll<n / 4>([&](auto c) XE_AI {
                        constexpr int at = 32 * P + 4 * decltype(c)::value, k = at % PB / 4, r = RG * G + at / PB;
                        simd<short, 64> q;
                        unroll<4>([&](auto b) XE_AI {
                            q.template select<16, 1>(16 * b) = rw.template select<16, 1>(17 * (4 * c + b) + 1);
                        });
                        simd<int, 32> qi = q.template bit_cast_view<int>();
                        simd<int, 32> s = es::dp4a<int>(simd<int, 32>(0), qi, x[k]);
                        simd<float, 16> f = simd<int, 16>(s.template select<16, 2>(0) + s.template select<16, 2>(1));
                        simd<float, 16> v = by4(xd.template select<4, 1>(4 * k)) * f;
                        if constexpr (k % 2 == 0) a0[r] = fmadd(by4(wd.template select<4, 1>(4 * c)), v, a0[r]);
                        else a1[r] = fmadd(by4(wd.template select<4, 1>(4 * c)), v, a1[r]);
                    });
                });
            });
        }
        simd<float, ROWS> out;
        unroll<ROWS>([&](auto r) XE_AI { out[int(r)] = tree_sum(a0[r], a1[r]); });
        es::block_store<float, ROWS>(a.y[m] + r0, out, es::properties{es::alignment<4>});
    }
};
// The same with C columns of inputs, back to back, and their outputs n_out apart: a row's weights are read once.
template <int NB, int PB, int ROWS, int C> struct Q8Cols {
    static constexpr int ROW = NB * 34, LB = PB < 32 ? PB : 32;   // a load's blocks
    static_assert(NB % PB == 0 && PB % 16 == 0 && PB % LB == 0);
    const uint8_t* w;
    const uint8_t* x;
    float* y;
    int n_out;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        const int r0 = int(it.get_global_id(0)) * ROWS;
        if (r0 < n_out) rows(r0);
    }
    XE_AI void rows(int r0) const {
        simd<float, 16> a[ROWS * C * 2];
        unroll<ROWS * C * 2>([&](auto i) XE_AI { a[i] = 0.0f; });
        for (int b0 = 0; b0 < NB; b0 += PB) {
            simd<int, 32> xv[C * PB / 4];
            simd<float, PB> xd[C];
            unroll<C>([&](auto j) XE_AI {
                unroll<PB / 16>([&](auto p) XE_AI {
                    simd<int, 16 * 9> raw;
                    load_dwords<16 * 9>(reinterpret_cast<const int*>(x) + 9 * (NB * j + b0) + 16 * 9 * p, raw);
                    unroll<16>([&](auto b) XE_AI {
                        constexpr int at = 16 * decltype(p)::value + decltype(b)::value;
                        xv[PB / 4 * j + at / 4].template select<8, 1>(8 * (at % 4)) = raw.template select<8, 1>(9 * b + 1);
                    });
                    simd<sycl::half, 16> h = raw.template bit_cast_view<sycl::half>().template select<16, 18>(0);
                    xd[j].template select<16, 1>(16 * p) = h;
                });
            });
            unroll<ROWS>([&](auto r) XE_AI {
                const uint8_t* wr = w + size_t(r0 + r) * ROW + 34 * b0;
                unroll<PB / LB>([&](auto p) XE_AI {
                    simd<int, LB * 34 / 4> raw;
                    load_dwords<LB * 34 / 4>(reinterpret_cast<const int*>(wr + LB * 34 * p), raw);
                    auto rw = raw.template bit_cast_view<short>();
                    simd<sycl::half, LB> wh = raw.template bit_cast_view<sycl::half>().template select<LB, 17>(0);
                    simd<float, LB> wd = wh;
                    unroll<LB / 4>([&](auto c) XE_AI {
                        constexpr int kk = LB / 4 * decltype(p)::value + decltype(c)::value;
                        simd<short, 64> q;
                        unroll<4>([&](auto b) XE_AI {
                            q.template select<16, 1>(16 * b) = rw.template select<16, 1>(17 * (4 * c + b) + 1);
                        });
                        simd<int, 32> qi = q.template bit_cast_view<int>();
                        simd<float, 16> d = by4(wd.template select<4, 1>(4 * c));
                        unroll<C>([&](auto j) XE_AI {
                            simd<int, 32> s = es::dp4a<int>(simd<int, 32>(0), qi, xv[PB / 4 * j + kk]);
                            simd<float, 16> f = simd<int, 16>(s.template select<16, 2>(0) + s.template select<16, 2>(1));
                            simd<float, 16> v = by4(xd[j].template select<4, 1>(4 * kk)) * f;
                            constexpr int at = (decltype(r)::value * C + decltype(j)::value) * 2 + kk % 2;
                            a[at] = fmadd(d, v, a[at]);
                        });
                    });
                });
            });
        }
        unroll<C>([&](auto j) XE_AI {
            simd<float, ROWS> out;
            unroll<ROWS>([&](auto r) XE_AI { out[int(r)] = tree_sum(a[(r * C + j) * 2], a[(r * C + j) * 2 + 1]); });
            es::block_store<float, ROWS>(y + size_t(j) * n_out + r0, out, es::properties{es::alignment<4>});
        });
    }
};
// Several matrices of one input in a launch: a thread's row is one matrix's.
template <int NB, int PB, int C> struct Q8ColsMany {
    int count;
    const uint8_t* x;
    const uint8_t* w[kMany];
    float* y[kMany];
    int t0[kMany + 1];
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        const int t = int(it.get_global_id(0));
        if (t >= t0[count]) return;
        int m = 0;
        while (t >= t0[m + 1]) ++m;
        Q8Cols<NB, PB, 1, C>{w[m], x, y[m], t0[m + 1] - t0[m]}.rows(t - t0[m]);
    }
};
template <int NB, int PB, int ROWS> void q8_launch(sycl::queue& q, Q8Args a, const int* n_out) {
    for (int i = 0; i < a.count; ++i) a.t0[i + 1] = a.t0[i] + n_out[i] / ROWS;
    q.parallel_for(sycl::nd_range<1>(size_t(a.t0[a.count] + WG - 1) / WG * WG, WG),
                   [k = Q8Kernel<NB, PB, ROWS>{a}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
}

// ---- MXFP4
XE_AI inline simd<uint32_t, 16> fp4_mag(simd<uint32_t, 16> m) {   // four codes' magnitudes, in halves
    simd<uint32_t, 16> b2 = (m >> 2) & 0x01010101u;
    return m + (m & (b2 * 3u)) + ((m & (m >> 1) & b2) << 1);
}
XE_AI inline simd<int, 16> fp4_bytes(simd<uint32_t, 16> q) {
    simd<uint32_t, 16> v = fp4_mag(q & 0x07070707u), sg = ((q >> 3) & 0x01010101u) * 0xFFu;
    simd<uint32_t, 16> neg = (simd<uint32_t, 16>(0x80808080u) - v) ^ 0x80808080u;
    return (v & ~sg) | (neg & sg);
}
constexpr int kSlots = 32;
struct MxArgs {
    const uint8_t* w[kSlots];
    const uint8_t* x[kSlots];
    float* y[kSlots];
    int threads;   // a matrix
};
// NB blocks a row, taken in pieces of PB blocks; ROWS rows a thread
template <int NB, int PB, int ROWS> struct MxKernel {
    static constexpr int NCH = NB / 4, ROW = NB * 17, NP = NB / PB;
    MxArgs a;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_FUNCTION {
        const int m = int(it.get_group(0)), t = int(it.get_global_id(1));
        if (t >= a.threads) return;
        const int* xp = reinterpret_cast<const int*>(a.x[m]);
        simd<int, 16> lo[NCH], hi[NCH];   // four blocks' values 0..15 and 16..31
        simd<float, NB> xd;
        unroll<NCH / 2>([&](auto p) XE_AI {   // eight blocks: 72 dwords
            simd<int, 72> raw;
            load_dwords<72>(xp + 72 * p, raw);
            unroll<8>([&](auto b) XE_AI {
                constexpr int at = 8 * decltype(p)::value + decltype(b)::value;
                lo[at / 4].template select<4, 1>(4 * (at % 4)) = raw.template select<4, 1>(9 * b + 1);
                hi[at / 4].template select<4, 1>(4 * (at % 4)) = raw.template select<4, 1>(9 * b + 5);
            });
            simd<sycl::half, 8> h = raw.template bit_cast_view<sycl::half>().template select<8, 18>(0);
            xd.template select<8, 1>(8 * p) = h;
        });
        const uint8_t* w0 = a.w[m] + size_t(t) * ROWS * ROW;
        simd<float, ROWS> out;
        const auto row = [&](int r, auto&& piece) XE_AI {
            simd<float, 16> a0 = 0.0f, a1 = 0.0f;
            unroll<NP>([&](auto p) XE_AI {
                simd<uint8_t, PB * 17> raw = piece(p);
                unroll<PB / 4>([&](auto c) XE_AI {
                    constexpr int k = PB / 4 * decltype(p)::value + decltype(c)::value;
                    simd<uint8_t, 64> q;
                    unroll<4>([&](auto b) XE_AI {
                        q.template select<16, 1>(16 * b) = raw.template select<16, 1>(17 * (4 * c + b) + 1);
                    });
                    simd<uint32_t, 16> qi = q.template bit_cast_view<uint32_t>();
                    simd<int, 16> s = es::dp4a<int>(simd<int, 16>(0), fp4_bytes(qi & 0x0F0F0F0Fu), lo[k]);
                    s = es::dp4a<int>(s, fp4_bytes((qi >> 4) & 0x0F0F0F0Fu), hi[k]);
                    // e8m0_half(): 2^(e - 128), the codes being in halves
                    simd<uint32_t, 4> e = raw.template select<4, 17>(17 * 4 * c);
                    simd<uint32_t, 4> bits = (e - 1u) << 23;
                    simd<uint32_t, 4> tiny = simd<uint32_t, 4>(0x00200000u) << e;
                    bits.merge(tiny, e < 2u);
                    simd<float, 4> wd = bits.template bit_cast_view<float>();
                    simd<float, 16> f = s;
                    simd<float, 16> v = by4(xd.template select<4, 1>(4 * k)) * f;
                    if constexpr (k % 2 == 0) a0 = fmadd(by4(wd), v, a0);
                    else a1 = fmadd(by4(wd), v, a1);
                });
            });
            out[r] = tree_sum(a0, a1);
        };
        if constexpr (NP == 1) {   // short rows: all of the thread's rows are whole lines together
            simd<int, ROWS * ROW / 4> all;
            load_dwords<ROWS * ROW / 4>(reinterpret_cast<const int*>(w0), all);
            unroll<ROWS>([&](auto r) XE_AI {
                row(r, [&](auto) XE_AI {
                    return simd<uint8_t, PB * 17>(all.template bit_cast_view<uint8_t>().template select<PB * 17, 1>(ROW * r));
                });
            });
        } else {
            for (int r = 0; r < ROWS; ++r)
                row(r, [&](auto p) XE_AI {
                    simd<int, PB * 17 / 4> raw;
                    load_dwords<PB * 17 / 4>(reinterpret_cast<const int*>(w0 + size_t(r) * ROW + PB * 17 * p), raw);
                    return simd<uint8_t, PB * 17>(raw.template bit_cast_view<uint8_t>());
                });
        }
        es::block_store<float, ROWS>(a.y[m] + t * ROWS, out);
    }
};

// ---- MXFP4, a prompt batch's rows as halves: up to 48 input rows a thread against 32 matrix rows (dpas)
//
// A code's bits put in a half's sign, low exponent and high mantissa bits are its value times 2^-14; times a half of the
// block's scale that is the weight, and dpas sums the products as floats: no sum of integers to scale a block.  A pair of
// inputs an instruction takes is the pair whose codes lie 16 bits apart, so the rows' values are stored in that order
// (prompt_place()).
using sycl::half;
// The weights go in divided by 2^4: exact for block scales of 2^-24 to 2^5 (NemoChonk's end at 2^-5); a smaller scale's
// values count as 0.
constexpr int kMxShift = 4;
constexpr int kPromptChunks = 6, kPromptMats = 2;   // of 8 input rows, of 16 matrix rows a thread
struct GroupedArgs {
    const uint8_t* w;
    const int64_t* at;
    const int32_t* bounds;
    const half* x;   // rows x K
    float* y;
    int64_t ldy;
    int rows, groups, passes;
    half* act;   // not null: y's squared ReLU goes here, rows x n_out in prompt_place()'s order, and not y
    float limit;
};
// a block of 32 values as halves in prompt_place()'s order
XE_AI inline simd<half, 32> placed(simd<float, 32> y) {
    simd<half, 32> h = y, o;
    unroll<8>([&](auto i) XE_AI {
        constexpr int I = decltype(i)::value;
        o.template select<4, 8>(I) = h.template select<4, 4>(int(prompt_place(I)));
    });
    return o;
}
XE_AI inline simd<float, 32> sqrelu32(simd<float, 32> x, float limit) {   // (limit tanh(max(x, 0) / limit))^2
    simd<float, 32> e = es::exp(simd<float, 32>(es::max<float>(x, simd<float, 32>(0.0f)) * (2.0f / limit)));
    simd<float, 32> z = (1.0f - 2.0f * simd<float, 32>(es::inv(simd<float, 32>(e + 1.0f)))) * limit;
    return z * z;
}
template <int NB> struct GroupedKernel {
    static constexpr int ROW = NB * 17, K = NB * 32;
    GroupedArgs a;
    // eight blocks of 16 rows: 34 dwords a row, column c of all rows in register c
    static XE_AI void columns(uintptr_t p, simd<uint32_t, 34 * 16>& c) {
        // A surface begins at a line and is no wider than its pitch: each eight blocks have their own, so that the
        // columns of a matrix that begins inside a line still lie within it.  A pitch of 408 bytes read wrong rows on
        // an Arc Pro B70, a multiple of 16 reads right: rows of 408 are taken from two surfaces, the even and the odd.
        constexpr int F = ROW % 16 ? 2 : 1, H = 16 / F;
        unroll<F>([&](auto f) XE_AI {
            const uintptr_t pf = p + f * ROW;
            const uint32_t* base = reinterpret_cast<const uint32_t*>(pf & ~uintptr_t(63));
            const int x = int(pf & 63) / 4;
            unroll<4>([&](auto i) XE_AI {
                simd<uint32_t, 8 * H> v = es::load_2d<uint32_t, 8, H, 1, true, false>(base, F * ROW - 1, H - 1, F * ROW - 1, x + 8 * i, 0);
                if constexpr (F == 1) c.template select<128, 1>(128 * i) = v;
                else c.template select<64, 2>(128 * i + f) = v;
            });
            simd<uint32_t, 2 * H> v = es::load_2d<uint32_t, 2, H, 1, true, false>(base, F * ROW - 1, H - 1, F * ROW - 1, x + 32, 0);
            if constexpr (F == 1) c.template select<32, 1>(512) = v;
            else c.template select<16, 2>(512 + f) = v;
        });
    }
    template <int RX, int RM> XE_AI void take(int m, int r0, int lo, int hi) const {
        static constexpr es::properties hints{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
        const uintptr_t p = reinterpret_cast<uintptr_t>(a.w + a.at[m]) + size_t(r0) * ROW;
        simd<float, 128 * RX * RM> acc = 0.0f;
        for (int u = 0; u < NB / 8; ++u) {
            simd<uint32_t, 34 * 16> col[RM];
            unroll<RM>([&](auto g) XE_AI { columns(p + size_t(u) * 136 + size_t(g) * 16 * ROW, col[g]); });
            unroll<8>([&](auto b) XE_AI {
                constexpr int B = decltype(b)::value;
                simd<half, 512> w[RM];
                unroll<RM>([&](auto g) XE_AI {
                    simd<uint32_t, 16> e = (col[g].template select<16, 1>(16 * (17 * B / 4)) >> (17 * B % 4 * 8)) & 0xFFu;
                    simd<int, 16> f = simd<int, 16>(e) - (98 + kMxShift);   // the scale's exponent as a half's
                    f = es::max<int>(es::min<int>(f, simd<int, 16>(30)), simd<int, 16>(0)) << 10;
                    simd<uint32_t, 16> two = simd<uint32_t, 16>(f) * 0x00010001u;
                    simd<half, 32> sc = two.template bit_cast_view<half>();
                    unroll<4>([&](auto j) XE_AI {
                        constexpr int first = (17 * B + 1) / 4 + decltype(j)::value, sh = (17 * B + 1) % 4 * 8;
                        simd<uint32_t, 16> q;
                        if constexpr (sh == 0) q = col[g].template select<16, 1>(16 * first);
                        else q = (col[g].template select<16, 1>(16 * first) >> sh) | (col[g].template select<16, 1>(16 * (first + 1)) << (32 - sh));
                        unroll<4>([&](auto n) XE_AI {
                            constexpr int s = 4 * decltype(n)::value;
                            simd<uint32_t, 16> v;
                            if constexpr (s == 12) v = (q & 0x80008000u) | ((q >> 3) & 0x0E000E00u);
                            else if constexpr (s == 8) v = ((q << 4) & 0x80008000u) | ((q << 1) & 0x0E000E00u);
                            else v = ((q << (12 - s)) & 0x80008000u) | ((q << (9 - s)) & 0x0E000E00u);
                            simd<half, 32> h = v.template bit_cast_view<half>();
                            w[g].template select<32, 1>(128 * j + 32 * n) = h * sc;
                        });
                    });
                });
                unroll<RX>([&](auto c) XE_AI {
                    simd<half, 256> x = es::load_2d<half, 16, 8, 2>(a.x, K * 2 - 1, a.rows - 1, K * 2 - 1, 256 * u + 32 * B, lo + 8 * c, hints);
                    unroll<RM>([&](auto g) XE_AI {
                        constexpr int at = 128 * (decltype(c)::value * RM + decltype(g)::value);
                        simd<float, 128> s = acc.template select<128, 1>(at);
                        s = es::xmx::dpas<8, 8, float>(s, simd<half, 256>(w[g].template select<256, 1>(0)), simd<half, 128>(x.template select<128, 1>(0)));
                        acc.template select<128, 1>(at) = es::xmx::dpas<8, 8, float>(s, simd<half, 256>(w[g].template select<256, 1>(256)), simd<half, 128>(x.template select<128, 1>(128)));
                    });
                });
            });
        }
        acc *= float(1 << kMxShift);
        if (a.act) {
            static_assert(RM == 2);
            unroll<RX * 8>([&](auto t) XE_AI {
                constexpr int at = 128 * RM * (decltype(t)::value / 8) + 16 * (decltype(t)::value % 8);
                const int r = lo + t;
                if (r >= hi) return;
                simd<float, 32> y;
                y.template select<16, 1>(0) = acc.template select<16, 1>(at);
                y.template select<16, 1>(16) = acc.template select<16, 1>(at + 128);
                es::block_store<half, 32>(a.act + size_t(r) * a.ldy + r0, placed(sqrelu32(y, a.limit)), es::properties{es::alignment<64>});
            });
            return;
        }
        unroll<RX * 8>([&](auto t) XE_AI {
            const int r = lo + t;
            if (r < hi) unroll<RM>([&](auto g) XE_AI {
                constexpr int c = decltype(t)::value / 8, k = decltype(t)::value % 8;
                es::block_store<float, 16>(a.y + size_t(r) * a.ldy + r0 + 16 * g, simd<float, 16>(acc.template select<16, 1>(128 * (c * RM + g) + 16 * k)), es::properties{es::alignment<4>});
            });
        });
    }
    static constexpr int RX = kPromptChunks, RM = kPromptMats;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_FUNCTION {
        const int m = int(it.get_group(0)), t = int(it.get_global_id(1));
        if (t >= a.groups * a.passes) return;
        const int lo = a.bounds[m] + t / a.groups * 8 * RX;
        const int hi = a.bounds[m + 1], left = hi - lo;
        if (left <= 0) return;
        const int r0 = t % a.groups * 16 * RM;
        if (left > 32) take<RX, RM>(m, r0, lo, hi);
        else if (left > 16) take<4, RM>(m, r0, lo, hi);
        else if (left > 8) take<2, RM>(m, r0, lo, hi);
        else take<1, RM>(m, r0, lo, hi);
    }
};

struct PlaceKernel {   // a thread a row of 768 values
    const float* x;
    const int32_t* ids;
    int64_t ld;
    half* y;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        const int r = int(it.get_global_id(0));
        const float* p = x + size_t(ids ? es::block_load<int, 1>(ids + r)[0] : r) * ld;
        unroll<6>([&](auto i) XE_AI {
            simd<float, 128> v = es::block_load<float, 128>(p + 128 * i, es::properties{es::alignment<8>});
            v = es::max<float>(es::min<float>(v, simd<float, 128>(65504.0f)), simd<float, 128>(-65504.0f));
            simd<half, 128> o;
            unroll<4>([&](auto b) XE_AI { o.template select<32, 1>(32 * b) = placed(v.template select<32, 1>(32 * b)); });
            es::block_store<half, 128>(y + size_t(r) * 768 + 128 * i, o, es::properties{es::alignment<64>});
        });
    }
};
struct ReduceKernel {   // a thread 256 of a token's 768 values
    const float* delta;
    const int32_t *off, *idx;
    const float* w;
    float* out;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        const int id = int(it.get_global_id(0)), t = id / 3, at = id % 3 * 256;
        simd<int, 2> be = es::block_load<int, 2>(off + t, es::properties{es::alignment<4>});
        const int b = be[0], e = be[1];
        if (b >= e) return;
        float* o = out + size_t(t) * 768 + at;
        simd<float, 256> s;
        unroll<2>([&](auto h) XE_AI { s.template select<128, 1>(128 * h) = es::block_load<float, 128>(o + 128 * h, es::properties{es::alignment<8>}); });
        for (int i = b; i < e; ++i) {
            const float* d = delta + size_t(es::block_load<int, 1>(idx + i)[0]) * 768 + at;
            const float f = es::block_load<float, 1>(w + i)[0];
            unroll<2>([&](auto h) XE_AI {
                simd<float, 128> v = es::block_load<float, 128>(d + 128 * h, es::properties{es::alignment<8>});
                s.template select<128, 1>(128 * h) += v * f;
            });
        }
        unroll<2>([&](auto h) XE_AI { es::block_store<float, 128>(o + 128 * h, simd<float, 128>(s.template select<128, 1>(128 * h)), es::properties{es::alignment<8>}); });
    }
};

// ---- Q2_K, Q3_K, Q6_K: blocks of 256 values.  Lane s of mmvq.cpp's 16 lanes a block is element s; the even blocks are
// lanes 0..15 of the sub-group (a0), the odd ones 16..31 (a1).  An input of 6144 values does not fit a thread's
// registers, so it goes piece by piece, PB blocks, over the thread's rows.
struct KX {   // eight Q8_1 blocks, a weight block's inputs
    simd<int, 16> v[4];       // v[g]: the values of blocks g and 4 + g
    simd<float, 8> d;
};
XE_AI inline void load_kx(const int* p, KX& x) {
    simd<int, 72> raw;
    load_dwords<72>(p, raw);
    unroll<4>([&](auto g) XE_AI {
        x.v[g].template select<8, 1>(0) = raw.template select<8, 1>(9 * g + 1);
        x.v[g].template select<8, 1>(8) = raw.template select<8, 1>(9 * (4 + g) + 1);
    });
    simd<sycl::half, 8> h = raw.template bit_cast_view<sycl::half>().template select<8, 18>(0);
    x.d = h;
}
// dwords of four sums each, [g][n][half], to lane order [n][g][half]
XE_AI inline simd<int, 16> k2_lanes(simd<int, 64> r) {
    simd<int, 32> a = r.select<32, 2>(0) + r.select<32, 2>(1);
    simd<int, 16> b = a.select<16, 2>(0) + a.select<16, 2>(1), o;
    auto s = b.bit_cast_view<int64_t>();
    auto t = o.bit_cast_view<int64_t>();
    t.select<4, 1>(0) = s.select<4, 2>(0);
    t.select<4, 1>(4) = s.select<4, 2>(1);
    return o;
}
template <int TY> struct KFmt;
template <> struct KFmt<10> {   // scales[16], qs[64], d, dmin
    static constexpr int BYTES = 84;
    struct X { KX x; simd<float, 16> d; simd<int, 16> sum; };
    static XE_AI void prepare(const int* p, X& o) {
        load_kx(p, o.x);
        o.d = o.x.d.template replicate_vs_w_hs<8, 1, 2, 0>(0);
        simd<int, 64> r;
        unroll<4>([&](auto g) XE_AI { r.template select<16, 1>(16 * g) = es::dp4a<int>(simd<int, 16>(0), simd<int, 16>(0x01010101), o.x.v[g]); });
        o.sum = k2_lanes(r);
    }
    template <int AT, int N> static XE_AI simd<float, 16> add(simd<uint8_t, N>& w, const X& x, simd<float, 16> acc) {
        simd<uint8_t, 16> sc = w.template select<16, 1>(AT);
        simd<uint8_t, 64> qb = w.template select<64, 1>(AT + 16);
        simd<uint32_t, 16> q = qb.template bit_cast_view<uint32_t>();
        simd<sycl::half, 2> dm = w.template select<4, 1>(AT + 80).template bit_cast_view<sycl::half>();
        simd<float, 2> df = dm;
        simd<int, 64> r;
        unroll<4>([&](auto g) XE_AI {
            simd<int, 16> v = (q >> (2 * g)) & 0x03030303u;
            r.template select<16, 1>(16 * g) = es::dp4a<int>(simd<int, 16>(0), v, x.x.v[g]);
        });
        simd<int, 16> sd = k2_lanes(r), s32 = sc;
        simd<float, 16> f = simd<int, 16>(sd * (s32 & 15)), m = simd<int, 16>(x.sum * (s32 >> 4));
        const float d = df[0], dmin = df[1];
        simd<float, 16> t = fmadd(simd<float, 16>(d), f, simd<float, 16>(m * -dmin));   // rounded as mmvq.cpp's is
        return fmadd(x.d, t, acc);
    }
};
// Q3_K and Q6_K: four groups a lane, the sum of xd * (codes . x * scale) over them, then times the block's scale
struct KFmtG {
    struct X { KX x; simd<float, 16> d[4]; };
    static XE_AI void prepare(const int* p, X& o) {
        load_kx(p, o.x);
        unroll<4>([&](auto g) XE_AI { o.d[g] = o.x.d.template replicate_vs_w_hs<2, 4, 8, 0>(g); });
    }
    template <int G> static XE_AI simd<float, 16> group(simd<int, 16> c, simd<int, 16>& sc, const X& x) {
        simd<int, 4> s4;
        s4.select<2, 1>(0) = sc.select<2, 1>(2 * G);
        s4.select<2, 1>(2) = sc.select<2, 1>(8 + 2 * G);
        return simd<int, 16>(es::dp4a<int>(simd<int, 16>(0), c, x.x.v[G]) * s4.replicate_vs_w_hs<4, 1, 4, 0>(0));
    }
    // rounded in the order that the compiler gave g_dot() of mmvq.cpp: group 1's product, group 0 fused to it, 2, 3
    static XE_AI simd<float, 16> finish(const simd<float, 16> (&f)[4], const X& x, float d, simd<float, 16> acc) {
        simd<float, 16> s = x.d[1] * f[1];
        s = fmadd(x.d[0], f[0], s);
        s = fmadd(x.d[2], f[2], s);
        s = fmadd(x.d[3], f[3], s);
        return fmadd(simd<float, 16>(d), s, acc);
    }
    static XE_AI simd<int, 16> minus(simd<uint32_t, 16> v, uint32_t k) { return ((v | 0x80808080u) - k) ^ 0x80808080u; }
};
template <> struct KFmt<11> : KFmtG {   // hmask[32], qs[64], scales[12], d
    static constexpr int BYTES = 110;
    template <int AT, int N> static XE_AI simd<float, 16> add(simd<uint8_t, N>& w, const X& x, simd<float, 16> acc) {
        simd<uint8_t, 32> hb = w.template select<32, 1>(AT);
        simd<uint8_t, 64> qb = w.template select<64, 1>(AT + 32);
        simd<uint32_t, 16> q = qb.template bit_cast_view<uint32_t>(), h;
        simd<uint32_t, 8> h8 = hb.template bit_cast_view<uint32_t>();
        h.template select<8, 1>(0) = h8;
        h.template select<8, 1>(8) = h8 >> 4;
        simd<int, 8> lo = w.template select<8, 1>(AT + 96);
        simd<int, 4> hi = w.template select<4, 1>(AT + 104);
        simd<int, 16> sc;
        sc.template select<8, 1>(0) = lo & 15;
        sc.template select<8, 1>(8) = lo >> 4;
        unroll<4>([&](auto k) XE_AI { sc.template select<4, 1>(4 * k) |= ((hi >> (2 * k)) & 3) << 4; });
        sc -= 32;
        simd<float, 16> f[4];
        unroll<4>([&](auto g) XE_AI {
            simd<uint32_t, 16> v = ((q >> (2 * g)) & 0x03030303u) | (((h >> int(g)) & 0x01010101u) << 2);
            f[g] = group<decltype(g)::value>(minus(v, 0x04040404u), sc, x);
        });
        simd<sycl::half, 1> dh = w.template select<2, 1>(AT + 108).template bit_cast_view<sycl::half>();
        simd<float, 1> d = dh;
        return finish(f, x, d[0], acc);
    }
};
template <> struct KFmt<14> : KFmtG {   // ql[128], qh[64], scales[16], d
    static constexpr int BYTES = 210;
    template <int AT, int N> static XE_AI simd<float, 16> add(simd<uint8_t, N>& w, const X& x, simd<float, 16> acc) {
        simd<uint8_t, 64> a = w.template select<64, 1>(AT), b = w.template select<64, 1>(AT + 64), c = w.template select<64, 1>(AT + 128);
        simd<uint32_t, 16> l[2], h = c.template bit_cast_view<uint32_t>();
        l[0].template select<8, 1>(0) = a.template bit_cast_view<uint32_t>().template select<8, 1>(0);
        l[0].template select<8, 1>(8) = b.template bit_cast_view<uint32_t>().template select<8, 1>(0);
        l[1].template select<8, 1>(0) = a.template bit_cast_view<uint32_t>().template select<8, 1>(8);
        l[1].template select<8, 1>(8) = b.template bit_cast_view<uint32_t>().template select<8, 1>(8);
        simd<uint8_t, 16> s8 = w.template select<16, 1>(AT + 192);
        simd<int, 16> sc = s8.template bit_cast_view<int8_t>();
        simd<float, 16> f[4];
        unroll<4>([&](auto g) XE_AI {
            constexpr int G = decltype(g)::value;
            simd<uint32_t, 16> v = ((l[G & 1] >> (4 * (G >> 1))) & 0x0F0F0F0Fu) | (((h >> (2 * G)) & 0x03030303u) << 4);
            f[G] = group<G>(minus(v, 0x20202020u), sc, x);
        });
        simd<sycl::half, 1> dh = w.template select<2, 1>(AT + 208).template bit_cast_view<sycl::half>();
        simd<float, 1> d = dh;
        return finish(f, x, d[0], acc);
    }
};
// Q5_K: a lane has 8 values of the chunks 2 p and 2 p + 1 (h = 0, 1)
template <> struct KFmt<13> {   // d, dmin, scales[12], qh[32], qs[128]
    static constexpr int BYTES = 176;
    struct X { simd<int, 32> v[2]; simd<float, 16> d[2]; simd<int, 16> sum[2]; };
    static XE_AI simd<int, 16> pairs(simd<int, 32> r) { return r.select<16, 2>(0) + r.select<16, 2>(1); }
    static XE_AI void prepare(const int* p, X& o) {
        simd<int, 72> raw;
        load_dwords<72>(p, raw);
        simd<sycl::half, 8> dh = raw.template bit_cast_view<sycl::half>().template select<8, 18>(0);
        simd<float, 8> d = dh;
        unroll<2>([&](auto h) XE_AI {
            unroll<4>([&](auto c) XE_AI { o.v[h].template select<8, 1>(8 * c) = raw.template select<8, 1>(9 * (2 * c + h) + 1); });
            o.d[h] = d.replicate_vs_w_hs<4, 2, 4, 0>(h);
            o.sum[h] = pairs(es::dp4a<int>(simd<int, 32>(0), simd<int, 32>(0x01010101), o.v[h]));
        });
    }
    template <int AT, int N> static XE_AI simd<float, 16> add(simd<uint8_t, N>& w, const X& x, simd<float, 16> acc) {
        simd<sycl::half, 2> dm = w.template select<4, 1>(AT).template bit_cast_view<sycl::half>();
        simd<float, 2> df = dm;
        simd<int, 12> k = w.template select<12, 1>(AT + 4);
        simd<int, 8> sc, mn;
        sc.select<4, 1>(0) = k.select<4, 1>(0) & 63;
        sc.select<4, 1>(4) = (k.select<4, 1>(8) & 15) | ((k.select<4, 1>(0) >> 6) << 4);
        mn.select<4, 1>(0) = k.select<4, 1>(4) & 63;
        mn.select<4, 1>(4) = (k.select<4, 1>(8) >> 4) | ((k.select<4, 1>(4) >> 6) << 4);
        simd<uint8_t, 32> hb = w.template select<32, 1>(AT + 16);
        simd<uint8_t, 128> qb = w.template select<128, 1>(AT + 48);
        simd<uint32_t, 8> h8 = hb.template bit_cast_view<uint32_t>();
        simd<uint32_t, 32> q = qb.template bit_cast_view<uint32_t>(), hi;
        unroll<4>([&](auto c) XE_AI { hi.template select<8, 1>(8 * c) = h8 >> (2 * int(c)); });
        simd<float, 16> f[2], m[2];
        unroll<2>([&](auto h) XE_AI {
            simd<int, 32> v = ((q >> (4 * int(h))) & 0x0F0F0F0Fu) | (((hi >> int(h)) & 0x01010101u) << 4);
            f[h] = simd<int, 16>(pairs(es::dp4a<int>(simd<int, 32>(0), v, x.v[h])) * sc.replicate_vs_w_hs<4, 2, 4, 0>(h));
            m[h] = simd<int, 16>(x.sum[h] * mn.replicate_vs_w_hs<4, 2, 4, 0>(h));
        });
        const float ds = df[0], dn = -float(df[1]);
        const simd<float, 16> d(ds), nd(dn);
        // rounded as the compiler rounds k_dot() of mmvq.cpp
        const simd<float, 16> sd = fmadd(x.d[0], f[0], simd<float, 16>(x.d[1] * f[1])), sm = fmadd(x.d[0], m[0], simd<float, 16>(x.d[1] * m[1]));
        return acc + fmadd(d, sd, simd<float, 16>(nd * sm));
    }
};
// C columns of inputs, back to back, and their outputs n_out apart: a row's weights are read once, and the compiler
// takes a block's codes apart once.
template <int TY, int PB, int ROWS, int C = 1> struct KKernel {
    using F = KFmt<TY>;
    static constexpr int PIECE = PB * F::BYTES, STEP = PB % 2 ? 2 : 1;
    KProduct p;
    int nb, threads;   // blocks a row, threads a matrix
    template <int ODD> XE_AI void piece(int b0, const uint8_t* w, const int* xp, simd<float, 16> (&a0)[ROWS * C], simd<float, 16> (&a1)[ROWS * C]) const {
        typename F::X x[PB * C];
        unroll<C>([&](auto c) XE_AI {
            unroll<PB>([&](auto i) XE_AI { F::prepare(xp + (nb * c + b0 + i) * 72, x[PB * c + i]); });
        });
        unroll<ROWS>([&](auto r) XE_AI {
            simd<int, PIECE / 4> raw;
            load_dwords<PIECE / 4, F::BYTES * PB % 8 ? 64 : 128>(reinterpret_cast<const int*>(w + size_t(r) * nb * F::BYTES + size_t(b0) * F::BYTES), raw);
            simd<uint8_t, PIECE> wb = raw.template bit_cast_view<uint8_t>();
            unroll<PB>([&](auto i) XE_AI {
                constexpr int I = decltype(i)::value;
                unroll<C>([&](auto c) XE_AI {
                    simd<float, 16>& to = (I + ODD) % 2 == 0 ? a0[r * C + c] : a1[r * C + c];
                    to = F::template add<I * F::BYTES>(wb, x[PB * c + I], to);
                });
            });
        });
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_FUNCTION {
        const int j = int(it.get_group(0)), t = int(it.get_global_id(1));
        if (t >= threads) return;
        const uint8_t* w = static_cast<const uint8_t*>(p.w);
        if (p.table) w = static_cast<const uint8_t*>(p.table[p.ids[j]]) + p.offset;
        w += size_t(t) * ROWS * nb * F::BYTES;
        rows(w, reinterpret_cast<const int*>(static_cast<const uint8_t*>(p.x) + size_t(j / p.x_every) * p.x_stride),
             p.y + size_t(j) * p.y_stride + t * ROWS);
    }
    XE_AI void rows(const uint8_t* w, const int* xp, float* y) const {   // a thread's rows, from w on
        simd<float, 16> a0[ROWS * C], a1[ROWS * C];
        unroll<ROWS * C>([&](auto r) XE_AI { a0[r] = 0.0f, a1[r] = 0.0f; });
        for (int b = 0; b < nb; b += STEP * PB) {
            piece<0>(b, w, xp, a0, a1);
            if constexpr (STEP == 2) piece<1>(b + PB, w, xp, a0, a1);
        }
        unroll<C>([&](auto c) XE_AI {
            simd<float, ROWS> out;
            unroll<ROWS>([&](auto r) XE_AI { out[r] = tree_sum(a0[r * C + c], a1[r * C + c]); });
            es::block_store<float, ROWS>(y + size_t(c) * threads * ROWS, out);
        });
    }
};
// Several matrices of one type and one input in a launch: a thread's rows are one matrix's.
template <int TY, int PB, int ROWS, int C = 1> struct KMany {
    int nb, count;
    const int* x;
    const uint8_t* w[kMany];
    float* y[kMany];
    int t0[kMany + 1];   // the matrices' first threads
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        const int t = int(it.get_global_id(0));
        if (t >= t0[count]) return;
        int m = 0;
        while (t >= t0[m + 1]) ++m;
        const int r0 = (t - t0[m]) * ROWS;
        KKernel<TY, PB, ROWS, C>{KProduct{}, nb, t0[m + 1] - t0[m]}.rows(w[m] + size_t(r0) * nb * KFmt<TY>::BYTES, x, y[m] + r0);
    }
};
template <int TY, int PB, int ROWS, int C = 1> void k_launch(sycl::queue& q, const KProduct& p, int n_in, int n_out) {
    const int threads = n_out / ROWS;
    q.parallel_for(sycl::nd_range<2>({size_t(p.count), size_t(threads + WG - 1) / WG * WG}, {1, WG}),
                   [k = KKernel<TY, PB, ROWS, C>{p, n_in / 256, threads}](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { k(it); });
}

// ---- F32, 2560 or 2048 inputs: gemv_sg_nw()'s sums (basic.cpp), of TH = 1,024 or 512 threads an output.  Thread i's sum
// is of values i, TH + i, 2 TH + i ..; each sub-group's 32 are then added as warp_sum() does, sub-group 0 first.
template <int N, int TH> struct F32Kernel {
    static constexpr int R = 2, B = 128;
    const float *w, *x;
    float* y;
    int threads;   // a token
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_FUNCTION {
        const int t = int(it.get_global_id(1)), tok = int(it.get_group(0));
        if (t >= threads) return;
        const float* wr = w + size_t(t) * R * N;
        const float* xr = x + size_t(tok) * N;
        constexpr es::properties near{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
        unroll<R * N / 64>([&](auto i) XE_AI { es::prefetch<int, 64>(reinterpret_cast<const int*>(wr + 64 * i), near); });
        simd<float, R> s = 0.0f;
        unroll<TH / B>([&](auto b) XE_AI {
            constexpr int at = B * decltype(b)::value, terms = (N - at + TH - 1) / TH;
            simd<float, B> acc[R];
            unroll<terms>([&](auto k) XE_AI {
                constexpr int o = at + TH * decltype(k)::value;
                simd<float, B> xv = es::block_load<float, B>(xr + o, es::properties{es::alignment<8>});
                unroll<R>([&](auto r) XE_AI {
                    simd<float, B> wv = es::block_load<float, B>(wr + r * N + o, es::properties{es::alignment<8>});
                    if constexpr (decltype(k)::value == 0) acc[r] = wv * xv;
                    else acc[r] = sycl::ext::intel::experimental::esimd::fma(wv, xv, acc[r]);
                });
            });
            unroll<R>([&](auto r) XE_AI {
                unroll<B / 32>([&](auto v) XE_AI {
                    s[int(r)] += tree_sum(acc[r].template select<16, 1>(32 * v), acc[r].template select<16, 1>(32 * v + 16));
                });
            });
        });
        es::block_store<float, R>(y + (size_t(tok) * threads + t) * R, s, es::properties{es::alignment<4>});
    }
};

// ---- norms of 2560 values.  The kernels they stand for sum the squares in 1,024 threads: thread i has values i, 1024 + i
// and 2048 + i, each 32 threads' sums are added as warp_sum() does and the 32 groups' in order.  Here a hardware thread
// has 128 of those, 8 threads a row.  Those files are built with the default floating-point model: the mean times an
// approximate reciprocal of n, fused with eps, and an approximate reciprocal square root (inkling.cpp, rms_scale()); and
// rms_rows() came out as x * scale * w, native_add_rms_norm_q8_1() as x * w * scale.
template <int N, int TH> struct NormKernel {   // TH: rms_norm()'s threads, sum_threads(N)
    static constexpr int T = 8, L = TH / T, PARTS = (N + TH - 1) / TH, SG = L / 32;
    NormChain c;
    int zero;   // 0, which the compiler does not know
    using Held = simd<float, PARTS * L>;   // values L t + TH k ..; of 2560 the last part only of the first four threads
    template <class F> static XE_AI void parts(bool last, F&& f) {
        unroll<PARTS - 1>(f);
        if (N % TH == 0 || last) f(std::integral_constant<int, PARTS - 1>{});
    }
    static XE_AI simd<float, L> load(const float* p) { return es::block_load<float, L>(p, es::properties{es::alignment<4>}); }
    static XE_AI simd<float, L> fmaL(simd<float, L> a, simd<float, L> b, simd<float, L> d) { return sycl::ext::intel::experimental::esimd::fma(a, b, d); }
    XE_AI float scale(Held& v, int t, bool third) const {
        simd<float, L> s = v.template select<L, 1>(0) * v.template select<L, 1>(0);
        parts(third, [&](auto k) XE_AI {
            constexpr int h = L * decltype(k)::value;
            if constexpr (h > 0) s = fmaL(v.template select<L, 1>(h), v.template select<L, 1>(h), s);
        });
        simd<float, SG> w;
        unroll<SG>([&](auto g) XE_AI { w[int(g)] = tree_sum(s.template select<16, 1>(32 * g), s.template select<16, 1>(32 * g + 16)); });
        es::slm_block_store<float, SG>(4 * SG * t, w);
        es::barrier();
        simd<float, T * SG> all = es::slm_block_load<float, T * SG>(0);
        float sum = 0.0f;
        unroll<T * SG>([&](auto g) XE_AI { sum += float(all[int(g)]); });
        es::barrier();
        simd<float, 1> m = sycl::ext::intel::experimental::esimd::fma(simd<float, 1>(sum), simd<float, 1>(es::inv(simd<float, 1>(float(N)))), simd<float, 1>(c.eps));
        return simd<float, 1>(es::rsqrt(m))[0];
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        es::slm_init<128>();
        const int row = int(it.get_group(0)), t = int(it.get_local_id(0));
        const size_t at = size_t(row) * N + L * t;
        const bool third = L * t < N % TH;
        Held v = 0.0f;
        parts(third, [&](auto k) XE_AI {
            constexpr int o = TH * decltype(k)::value, h = L * decltype(k)::value;
            if (c.wts) {
                simd<float, L> s = 0.0f;
                int e = 0;
                const auto some = [&](auto many) XE_AI {   // so many experts' values are on their way at once
                    constexpr int M = decltype(many)::value;
                    simd<float, L> xe[M];
                    unroll<M>([&](auto i) XE_AI { xe[i] = load(c.x + size_t(row * c.used + e + i) * N + L * t + o); });
                    simd<float, M> we = es::block_load<float, M>(c.wts + row * c.used + e, es::properties{es::alignment<4>});
                    unroll<M>([&](auto i) XE_AI { const float f = we[int(i)]; s = fmaL(simd<float, L>(f), xe[i], s); });
                    e += M;
                };
                while (e + 4 <= c.used) some(std::integral_constant<int, 4>{});
                while (e + 2 <= c.used) some(std::integral_constant<int, 2>{});
                while (e < c.used) some(std::integral_constant<int, 1>{});
                simd<float, L> to = load(c.acc + at + o);
                if (c.gate) {
                    const float ga = simd<float, 1>(es::block_load<float, 1>(c.gate + row))[0];
                    to *= ga;
                    to.template bit_cast_view<int>() ^= zero;   // rounded here, as below
                }
                to += s;
                if (!c.w1) {
                    to = load(c.r + at + o) + to;
                    es::block_store<float, L>(c.r + at + o, to, es::properties{es::alignment<4>});
                }
                v.template select<L, 1>(h) = to;
            } else if (c.w1) {
                v.template select<L, 1>(h) = load(c.x + at + o);
            } else {
                v.template select<L, 1>(h) = load(c.r + at + o);
                if (c.x) {
                    v.template select<L, 1>(h) += load(c.x + at + o);
                    es::block_store<float, L>(c.r + at + o, simd<float, L>(v.template select<L, 1>(h)), es::properties{es::alignment<4>});
                }
            }
        });
        if (c.w1) {
            const float s = scale(v, t, third);
            parts(third, [&](auto k) XE_AI {
                constexpr int o = TH * decltype(k)::value, h = L * decltype(k)::value;
                simd<float, L> w = load(c.w1 + L * t + o), a = v.template select<L, 1>(h);
                simd<float, L> b = a * s * w;
                b.template bit_cast_view<int>() ^= zero;   // rounded here: the compiler would fuse the product with the sum
                b += load(c.r + at + o);
                v.template select<L, 1>(h) = b;
                es::block_store<float, L>(c.r + at + o, b, es::properties{es::alignment<4>});
            });
        }
        if (!c.y) return;
        const float s = scale(v, t, third);
        parts(third, [&](auto k) XE_AI {
            constexpr int o = TH * decltype(k)::value, h = L * decltype(k)::value;
            simd<float, L> w = load(c.w2 + L * t + o), a = v.template select<L, 1>(h);
            simd<float, L> b = a * w * s;
            es::block_store<float, L>(c.y + at + o, b, es::properties{es::alignment<4>});
            simd<int, 9 * SG> out;
            unroll<SG>([&](auto g) XE_AI {
                constexpr int i = decltype(g)::value;
                simd<float, 32> x = b.template select<32, 1>(32 * i);
                const auto finite = [](float f) XE_AI { return f > 65504.0f ? 65504.0f : f < -65504.0f ? -65504.0f : f; };
                const float top = es::hmax<float>(simd<float, 32>(es::abs(x)));
                const float d = finite(top * (1.0f / 127.0f)), sum = finite(tree_sum(x.template select<16, 1>(0), x.template select<16, 1>(16)));
                simd<int, 32> q = 0;
                if (top != 0.0f) {   // to the nearest, halves away from zero
                    // times the card's approximate reciprocal, as the default model divides.  A quotient next to a half
                    // may still round to the other code: one value in some 70 million (an exact quotient: one in a million)
                    simd<float, 32> f = x * float(simd<float, 1>(es::inv(simd<float, 1>(d)))[0]), m = es::abs(f), z = es::rndz<float>(m);
                    z.merge(z + 1.0f, m - z >= 0.5f);
                    z = es::min<float>(z, 127.0f);
                    z.merge(-z, f < 0.0f);
                    q = z;
                }
                simd<sycl::half, 2> ds;
                ds[0] = sycl::half(d), ds[1] = sycl::half(sum);
                out.template select<1, 1>(9 * i) = ds.template bit_cast_view<int>();
                simd<int8_t, 32> qb = q;
                out.template select<8, 1>(9 * i + 1) = qb.template bit_cast_view<int>();
            });
            int* to = reinterpret_cast<int*>(static_cast<uint8_t*>(c.yq) + (at + o) / 32 * 36);
            es::block_store<int, 8 * SG>(to, simd<int, 8 * SG>(out.template select<8 * SG, 1>(0)), es::properties{es::alignment<4>});
            es::block_store<int, SG>(to + 8 * SG, simd<int, SG>(out.template select<SG, 1>(8 * SG)), es::properties{es::alignment<4>});
        });
    }
};

bool card_ok(sycl::queue& q) {
    return on() && poly::xe::detect_intel_gen(q.get_device()) == poly::xe_caps::IntelGpuGen::Battlemage;
}
bool aligned(const void* p, size_t n) { return reinterpret_cast<uintptr_t>(p) % n == 0; }
}  // namespace

bool& on() {
    static bool v = [] {
        const char* e = std::getenv("STRATA_SYCL_XE2_MMVQ");
        return !(e && e[0] == '0');
    }();
    return v;
}

bool norm_chain(sycl::queue& q, const NormChain& c, int n) {
    static volatile int zero_ = 0;
    const int zero = zero_;
    if ((n != 2560 && n != 2048) || c.rows < 1 || (c.y && !c.yq) || !card_ok(q)) return false;
    for (const void* p : {(const void*) c.x, (const void*) c.wts, (const void*) c.acc, (const void*) c.gate, (const void*) c.w1, (const void*) c.r, (const void*) c.w2, (const void*) c.y, (const void*) c.yq})
        if (!aligned(p, 4)) return false;
    const sycl::nd_range<1> nd(size_t(c.rows) * 8, 8);
    if (n == 2560) q.parallel_for(nd, [k = NormKernel<2560, 1024>{c, zero}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    else q.parallel_for(nd, [k = NormKernel<2048, 512>{c, zero}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    return true;
}

template <int N, int TH> void f32_launch(sycl::queue& q, const float* w, const float* x, float* y, int threads, int rows) {
    q.parallel_for(sycl::nd_range<2>({size_t(rows), size_t(threads + WG - 1) / WG * WG}, {1, WG}),
                   [k = F32Kernel<N, TH>{w, x, y, threads}](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { k(it); });
}
bool gemv_f32(sycl::queue& q, const float* w, const float* x, float* y, int n_in, int n_out, int rows) {
    if ((n_in != 2560 && n_in != 2048) || n_out < 2 || n_out % 2 || rows < 1 || rows > 8 || !card_ok(q)) return false;
    if (!aligned(w, 8) || !aligned(x, 8) || !aligned(y, 4)) return false;
    if (n_in == 2560) f32_launch<2560, 1024>(q, w, x, y, n_out / 2, rows);
    else f32_launch<2048, 512>(q, w, x, y, n_out / 2, rows);
    return true;
}

bool q8_many(sycl::queue& q, const void* const* w, const void* const* x, float* const* y, const int* n_out, int count,
             int n_in) {
    if (count < 1 || count > kMany || !card_ok(q)) return false;
    Q8Args a{};
    a.count = count;
    for (int i = 0; i < count; ++i) {
        if (n_out[i] < 1 || n_out[i] % 4 || !aligned(w[i], 8) || !aligned(x[i], 8) || !aligned(y[i], 4)) return false;
        a.w[i] = static_cast<const uint8_t*>(w[i]);
        a.x[i] = static_cast<const uint8_t*>(x[i]);
        a.y[i] = y[i];
    }
    // Blocks of the inputs at a time and rows a thread.  On an Arc Pro B70, 1, 2 and 4 rows: 2560 x 6144 34.1, 32.6,
    // 33.5 us (mmvq.cpp's kernel 36.9); 6144 x 2560 33.3, 34.6, 37.7 (48.5); 12288 x 4096 99.7, 101.9, 103.8 (113.3)
#define Q8_CASE(n, pb, rows) case n: q8_launch<n / 32, pb, rows>(q, a, n_out); return true;
    switch (n_in) {
        Q8_CASE(512, 16, 2) Q8_CASE(1536, 48, 2) Q8_CASE(2048, 64, 2) Q8_CASE(2560, 80, 2) Q8_CASE(3072, 96, 2) Q8_CASE(3584, 112, 2)
        Q8_CASE(4096, 64, 1) Q8_CASE(6144, 96, 1) Q8_CASE(12288, 96, 1)
        default: return false;
    }
#undef Q8_CASE
}

bool q8_cols(sycl::queue& q, const void* const* w, const void* x, float* const* y, const int* n_out, int count, int n_in, int cols) {
    if (cols < 2 || cols > 4 || count < 1 || count > kMany || !aligned(x, 8) || !card_ok(q)) return false;
    int t0[kMany + 1] = {};
    for (int i = 0; i < count; ++i) {
        if (n_out[i] < 4 || n_out[i] % 4 || !aligned(w[i], 8) || !aligned(y[i], 4)) return false;
        t0[i + 1] = t0[i] + n_out[i];
    }
    // One row a thread, on an Arc Pro B70: 6144 x 2560 takes 32.1, 34.7 and 36.8 us with 2, 3 and 4 columns, with two
    // rows 34.0, 37.2 and 41.9 (mmvq.cpp's kernel 65.8 and 76.6 with 2 and 4)
    const sycl::nd_range<1> nd(size_t(t0[count] + WG - 1) / WG * WG, WG);
    auto go = [&](auto nb, auto pb) {
        auto one = [&](auto c) {
            constexpr int NB = decltype(nb)::value, PB = decltype(pb)::value, C = decltype(c)::value;
            if (count > 1) {
                Q8ColsMany<NB, PB, C> k{};
                k.count = count, k.x = static_cast<const uint8_t*>(x);
                for (int i = 0; i < count; ++i) k.w[i] = static_cast<const uint8_t*>(w[i]), k.y[i] = y[i], k.t0[i + 1] = t0[i + 1];
                q.parallel_for(nd, [k](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
                return;
            }
            const Q8Cols<NB, PB, 1, C> k{static_cast<const uint8_t*>(w[0]), static_cast<const uint8_t*>(x), y[0], n_out[0]};
            q.parallel_for(nd, [k](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
        };
        if (cols == 2) one(std::integral_constant<int, 2>{});
        else if (cols == 3) one(std::integral_constant<int, 3>{});
        else one(std::integral_constant<int, 4>{});
    };
    using std::integral_constant;
#define Q8_CASE(n, pb) case n: go(integral_constant<int, n / 32>{}, integral_constant<int, pb>{}); return true;
    switch (n_in) {
        Q8_CASE(512, 16) Q8_CASE(1536, 16) Q8_CASE(2048, 32) Q8_CASE(2560, 16) Q8_CASE(3072, 32) Q8_CASE(3584, 16) Q8_CASE(4096, 32)
        Q8_CASE(6144, 32) Q8_CASE(12288, 32)
        default: return false;
    }
#undef Q8_CASE
}

bool mxfp4_slots(sycl::queue& q, const void* const* w, const void* const* x, float* const* y, int count, int n_in,
                 int n_out) {
    if ((n_in != 768 && n_in != 4096) || n_out < 1 || n_out % 8 || count < 1 || count > kSlots || !card_ok(q)) return false;
    MxArgs a{};
    for (int i = 0; i < count; ++i) {
        if (!aligned(w[i], 8) || !aligned(x[i], 8) || !aligned(y[i], 4)) return false;
        a.w[i] = static_cast<const uint8_t*>(w[i]);
        a.x[i] = static_cast<const uint8_t*>(x[i]);
        a.y[i] = y[i];
    }
    const int rows = n_in == 768 ? 8 : 4;
    a.threads = n_out / rows;
    const sycl::nd_range<2> r({size_t(count), size_t(a.threads + WG - 1) / WG * WG}, {1, WG});
    if (n_in == 768) q.parallel_for(r, [k = MxKernel<24, 24, 8>{a}](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { k(it); });
    else q.parallel_for(r, [k = MxKernel<128, 32, 4>{a}](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { k(it); });
    return true;
}

// The kernel for `rows` outputs of a type and an input: go(type, blocks at a time, rows a thread).  False: none.
// Rows a thread, on an Arc Pro B70: few enough that the threads fill the card, more once they do.  Q2_K 2560 x 512:
// 3.1 us with 1 row, 5.2 with 4; 2560 x 3072: 8.0, 7.0, 7.6 with 1, 2, 4; Q3_K 6144 x 2560: 18.3, 15.5, 20.1.
template <int I> using Int = std::integral_constant<int, I>;
template <class G> bool k_shape(int ty, int n_in, int rows, G&& go) {
    if (ty == 10 && n_in == 2560) {
        if (rows <= 1024) go(Int<10>{}, Int<5>{}, Int<1>{});
        else if (rows <= 4096) go(Int<10>{}, Int<5>{}, Int<2>{});
        else go(Int<10>{}, Int<5>{}, Int<4>{});
    } else if (ty == 11 && n_in == 6144) go(Int<11>{}, Int<4>{}, Int<2>{});
    else if (ty == 11 && n_in == 512) go(Int<11>{}, Int<2>{}, Int<4>{});
    else if (ty == 14 && n_in == 2560) go(Int<14>{}, Int<2>{}, Int<4>{});
    // (IQ4_XS, its values looked up in a table in registers, was slower than mmvq.cpp's kernel: 122.7 against 124.6 tok/s)
    else if (ty == 13 && (n_in == 512 || n_in == 2048)) go(Int<13>{}, Int<2>{}, Int<2>{});
    // Ornith 35B, 1, 2 and 4 rows a thread: 111.7, 109.3, 105.7 tok/s
    else if (ty == 14 && (n_in == 512 || n_in == 2048 || n_in == 4096)) go(Int<14>{}, Int<2>{}, Int<1>{});
    else return false;
    return true;
}
bool k_product(sycl::queue& q, int ty, const KProduct& p, int n_in, int n_out) {
    if (n_in % 256 || n_out < 1 || n_out % 4 || p.count < 1 || !card_ok(q)) return false;
    if (!aligned(p.w, 8) || !aligned(p.x, 4) || !aligned(p.y, 4) || p.offset % 8) return false;   // a table's matrices: 8 at least
    return k_shape(ty, n_in, n_out * p.count, [&](auto t, auto pb, auto rows) {
        k_launch<decltype(t)::value, decltype(pb)::value, decltype(rows)::value>(q, p, n_in, n_out);
    });
}
bool same_x(sycl::queue& q, int ty, const void* const* w, const void* x, float* const* y, const int* n_out, int count, int n_in, int cols) {
    if (count < 1 || count > kMany) return false;
    if (cols > 1) return ty == 8 ? q8_cols(q, w, x, y, n_out, count, n_in, cols) : k_cols(q, ty, w, x, y, n_out, count, n_in, cols);
    if (ty == 8) {
        const void* xs[kMany];
        for (int i = 0; i < count; ++i) xs[i] = x;
        return q8_many(q, w, xs, y, n_out, count, n_in);
    }
    if (n_in % 256 || !aligned(x, 4) || !card_ok(q)) return false;
    int all = 0;
    for (int i = 0; i < count; ++i) {
        if (n_out[i] < 1 || n_out[i] % 4 || !aligned(w[i], 8) || !aligned(y[i], 4)) return false;
        all += n_out[i];
    }
    return k_shape(ty, n_in, all, [&](auto t, auto pb, auto rows) {
        constexpr int ROWS = decltype(rows)::value;
        KMany<decltype(t)::value, decltype(pb)::value, ROWS> k{};
        k.nb = n_in / 256, k.count = count, k.x = static_cast<const int*>(x);
        for (int i = 0; i < count; ++i) k.w[i] = static_cast<const uint8_t*>(w[i]), k.y[i] = y[i], k.t0[i + 1] = k.t0[i] + n_out[i] / ROWS;
        q.parallel_for(sycl::nd_range<1>(size_t(k.t0[count] + WG - 1) / WG * WG, WG), [k](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    });
}

bool k_cols(sycl::queue& q, int ty, const void* const* w, const void* x, float* const* y, const int* n_out, int count, int n_in, int cols) {
    if (cols < 2 || cols > 4 || count < 1 || count > kMany || n_in % 512 || !aligned(x, 4) || !card_ok(q)) return false;
    int all = 0;
    for (int i = 0; i < count; ++i) {
        if (n_out[i] < 4 || n_out[i] % 4 || !aligned(w[i], 8) || !aligned(y[i], 4)) return false;
        all += n_out[i];
    }
    KProduct p;
    p.w = w[0], p.x = x, p.y = y[0];
    // Rows a thread, on an Arc Pro B70 with 4 columns, 1 and 2 rows (mmvq.cpp's kernel): Q6_K 2560 x 128000 583, 504 us
    // (966); Q3_K 6144 x 2560 36.8, 27.0 (57.8); Q2_K 2560 x 6144 25.1, 23.5 (26.2), but 2560 x 512 6.6, 9.3 (6.5)
    auto go = [&](auto t) {
        constexpr int TY = decltype(t)::value;
        auto r = [&](auto rows) {
            constexpr int ROWS = decltype(rows)::value;
            auto one = [&](auto c) {
                constexpr int C = decltype(c)::value;
                if (count == 1) return k_launch<TY, 2, ROWS, C>(q, p, n_in, n_out[0]);
                KMany<TY, 2, ROWS, C> k{};
                k.nb = n_in / 256, k.count = count, k.x = static_cast<const int*>(x);
                for (int i = 0; i < count; ++i) k.w[i] = static_cast<const uint8_t*>(w[i]), k.y[i] = y[i], k.t0[i + 1] = k.t0[i] + n_out[i] / ROWS;
                q.parallel_for(sycl::nd_range<1>(size_t(k.t0[count] + WG - 1) / WG * WG, WG), [k](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
            };
            if (cols == 2) one(std::integral_constant<int, 2>{});
            else if (cols == 3) one(std::integral_constant<int, 3>{});
            else one(std::integral_constant<int, 4>{});
        };
        if (all <= 1024) r(std::integral_constant<int, 1>{});
        else r(std::integral_constant<int, 2>{});
    };
    if (ty == 10) go(std::integral_constant<int, 10>{});
    else if (ty == 11) go(std::integral_constant<int, 11>{});
    else if (ty == 14) go(std::integral_constant<int, 14>{});
    else return false;
    return true;
}

bool& prompt_on() {
    static bool v = [] {
        const char* e = std::getenv("STRATA_SYCL_XE2_PROMPT");
        return !(e && e[0] == '0');
    }();
    return v;
}

bool prompt_rows(sycl::queue& q, int K, const void* xq) {
    return prompt_on() && (K == 768 || K == 4096) && aligned(xq, 64) && card_ok(q);
}

void mxfp4_grouped(sycl::queue& q, const void* W, const int64_t* at, int n_out, int K, int n_mats, const void* xq,
                   const int32_t* bounds, int64_t total_rows, int max_rows, float* Y, int64_t ldy, void* act, float limit) {
    if (n_mats < 1 || max_rows < 1) return;
    const int per = 8 * kPromptChunks;
    const GroupedArgs a{static_cast<const uint8_t*>(W), at, bounds, static_cast<const half*>(xq), Y, ldy, int(total_rows),
                        n_out / (16 * kPromptMats), (max_rows + per - 1) / per, static_cast<half*>(act), limit};
    const sycl::nd_range<2> r({size_t(n_mats), size_t(a.groups * a.passes + WG - 1) / WG * WG}, {1, WG});
    const sycl::ext::oneapi::experimental::properties big{sycl::ext::intel::experimental::grf_size<256>};
    if (K == 768) q.parallel_for(r, big, [k = GroupedKernel<24>{a}](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { k(it); });
    else q.parallel_for(r, big, [k = GroupedKernel<128>{a}](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { k(it); });
}

bool prompt_place_rows(sycl::queue& q, const float* x, const int32_t* ids, int64_t ld, int rows, int K, void* xq) {
    if (K != 768 || ld % 2 || !aligned(x, 8)) return false;
    q.parallel_for(sycl::nd_range<1>(rows, 1), [k = PlaceKernel{x, ids, ld, static_cast<half*>(xq)}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    return true;
}

bool prompt_reduce(sycl::queue& q, const float* delta, const int32_t* off, const int32_t* idx, const float* w, int n_tokens, int latent, float* out) {
    if (!prompt_on() || latent != 768 || !aligned(delta, 8) || !aligned(out, 8) || !card_ok(q)) return false;
    q.parallel_for(sycl::nd_range<1>(size_t(n_tokens) * 3, 3), [k = ReduceKernel{delta, off, idx, w, out}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    return true;
}

}  // namespace strata::kernels::xe2
