// engine/sycl/src/poly/attend_xe2.cpp - a decoded token's attention on Battlemage, in ESIMD.
//
// attend_kernel() (basic.cpp) walks a head's keys four at a time in eight threads, and each step waits for its keys,
// then for its values: 39 us for 48 heads and 400 keys on an Arc Pro B70, which reads them in 2.  Here a thread takes
// 64 keys and up to four heads of one KV group: it asks for all their keys and values at once, forms the 64 scores,
// then adds up the values.  A second launch merges a head's runs.  The runs lie at fixed places (run r of the cache is
// keys r * span .. (r + 1) * span - 1), and one without keys adds nothing, so a row has the same bits alone, among a
// window's guesses and with a recording's room.  They are not attend_kernel()'s bits: the sums go in another order.
#include "attend_xe2.hpp"

#include "xe.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <utility>

namespace strata::poly::xe2 {
namespace {
namespace es = sycl::ext::intel::esimd;
using es::simd;
using sycl::half;
#define XE_AI __attribute__((always_inline))
constexpr int WG = 16, CHUNK = 32, MAX_RUNS = 256;

template <class F, int... I> XE_AI inline void unroll_(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F> XE_AI inline void unroll(F&& f) { unroll_(f, std::make_integer_sequence<int, N>{}); }

template <int N> XE_AI inline void fetch(const void* p) {   // N dwords into the caches
    es::prefetch<int, N>(static_cast<const int*>(p),
                         es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
}
XE_AI inline float sum16(simd<float, 16> v) {
    simd<float, 8> v8 = v.select<8, 1>(0) + v.select<8, 1>(8);
    simd<float, 4> v4 = v8.select<4, 1>(0) + v8.select<4, 1>(4);
    simd<float, 2> v2 = v4.select<2, 1>(0) + v4.select<2, 1>(2);
    return float(v2[0]) + float(v2[1]);
}
// DIM values, 128 at a time: the longest block a load or store takes
template <int DIM, class T> XE_AI inline simd<T, DIM> load_row(const T* p) {
    simd<T, DIM> v;
    unroll<DIM / 128>([&](auto i) XE_AI {
        constexpr int at = 128 * decltype(i)::value;
        v.template select<128, 1>(at) = es::block_load<T, 128>(p + at, es::properties{es::alignment<8>});
    });
    return v;
}
// the sums of TILE rows of 16, halves added as sum16() adds them
template <int TILE> XE_AI inline simd<float, TILE> sums(simd<float, 16 * TILE> v) {
    simd<float, 8 * TILE> a = v.template replicate_vs_w_hs<TILE, 16, 8, 1>(0) + v.template replicate_vs_w_hs<TILE, 16, 8, 1>(8);
    simd<float, 4 * TILE> b = a.template replicate_vs_w_hs<TILE, 8, 4, 1>(0) + a.template replicate_vs_w_hs<TILE, 8, 4, 1>(4);
    simd<float, 2 * TILE> c = b.template replicate_vs_w_hs<TILE, 4, 2, 1>(0) + b.template replicate_vs_w_hs<TILE, 4, 2, 1>(2);
    return c.template select<TILE, 2>(0) + c.template select<TILE, 2>(1);
}
template <int N> XE_AI inline simd<float, N> fmadd(simd<float, N> a, simd<float, N> b, simd<float, N> c) {
    return sycl::ext::intel::experimental::esimd::fma(a, b, c);
}

// The keys a run of a row that attends n keys: short runs keep a small attention quick, long ones the merging of a long
// one.  A row's own keys choose, so its bits do not depend on the call around it.  Heads of 256 values take 64 at least:
// with 32 the runs of a call that brings no more room than attend()'s contract asks for would not always fit.
XE_AI inline int span_of(int n, int dim) {
    if (n <= 1024 && dim <= 128) return CHUNK;
    int span = 2 * CHUNK;
    while ((n - 1) / span >= MAX_RUNS) span *= 2;
    return span;
}

struct Args {
    const float* q;
    const half *kc, *vc;
    const long long* at;
    long long pos;
    int first, rows, all, n_head, kv_heads, window, ring, splits;
    float scale;
    bool whole;
    float *meta, *vals;   // a run's maximum and sum; its values
    float* out;
};

struct Row {   // the keys lo .. hi of row t; 32 bits: the card emulates 64-bit division and multiplication
    int lo, hi, span;
    XE_AI Row(const Args& a, int t, int dim) {
        int base = int(a.pos);
        if (a.at) base = int(simd<int64_t, 1>(es::block_load<int64_t, 1>(reinterpret_cast<const int64_t*>(a.at)))[0]);
        const int p = base + a.first + t;
        hi = a.whole ? base + a.all - 1 : p;
        lo = a.window > 0 && p >= a.window ? p - a.window + 1 : 0;
        span = span_of(hi - lo + 1, dim);
    }
};

// H heads of DIM values and TILE keys at a time: 128 registers hold them
template <int DIM, int H> struct Runs {
    static constexpr int TILE = 512 / DIM;
    Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        const int id = int(it.get_global_id(0)), groups = a.n_head / H;
        if (id >= a.rows * groups * a.splits) return;
        const int run = id % a.splits, hg = id / a.splits % groups, t = id / a.splits / groups;
        const int h0 = hg * H, g = h0 / (a.n_head / a.kv_heads);
        const Row w(a, t, DIM);
        const int b0 = (w.lo / w.span + run) * w.span, end = b0 + w.span - 1;
        const int r0 = w.lo > b0 ? w.lo : b0, r1 = w.hi < end ? w.hi : end;
        constexpr float ninf = -std::numeric_limits<float>::infinity();
        simd<float, DIM> acc[H];
        simd<float, H> m = ninf, l = 0.0f;
        unroll<H>([&](auto h) XE_AI { acc[h] = 0.0f; });
        if (r0 <= r1) {
            simd<float, DIM> qv[H];
            unroll<H>([&](auto h) XE_AI {
                qv[h] = load_row<DIM>(a.q + (size_t(t) * a.n_head + h0 + h) * DIM);
            });
            const int row_b = a.kv_heads * DIM * 2, col_b = g * DIM * 2, slot0 = a.ring > 0 ? r0 % a.ring : r0;
            const simd<int, TILE> iota(0, 1);
            // the byte offsets of keys k .. k + TILE - 1; one past the run's ends reads its first
            const auto places = [&](int k, es::simd_mask<TILE>& out_of) XE_AI {
                simd<int, TILE> key = iota + k;
                out_of = (key < r0) | (key > r1);
                simd<int, TILE> slot = key + (slot0 - r0);
                slot.merge(simd<int, TILE>(slot0), out_of);
                if (a.ring > 0) slot.merge(slot - a.ring, slot >= a.ring);   // a run is no longer than the ring
                return simd<int, TILE>(slot * row_b + col_b);
            };
            const auto *kb = reinterpret_cast<const char*>(a.kc), *vb = reinterpret_cast<const char*>(a.vc);
            const auto load = [&](const char* from, const simd<int, TILE>& off, simd<half, DIM * TILE>& to) XE_AI {
                unroll<TILE>([&](auto k) XE_AI {
                    to.template select<DIM, 1>(DIM * k) = load_row<DIM>(reinterpret_cast<const half*>(from + unsigned(int(off[k]))));
                });
            };
            for (int c0 = b0 + (r0 - b0) / CHUNK * CHUNK; c0 <= r1; c0 += CHUNK) {
                es::simd_mask<TILE> none;
                const int kf = c0 > r0 ? c0 : c0 + (r0 - c0) / TILE * TILE, kl = c0 + CHUNK - 1 < r1 ? c0 + CHUNK - 1 : r1;
                for (int k0 = kf; k0 <= kl; k0 += TILE) {
                    const simd<int, TILE> off = places(k0, none);
                    unroll<TILE>([&](auto k) XE_AI {
                        unroll<DIM / 128>([&](auto i) XE_AI {
                            fetch<64>(kb + unsigned(int(off[k])) + 256 * i);
                            fetch<64>(vb + unsigned(int(off[k])) + 256 * i);
                        });
                    });
                }
                simd<float, H * CHUNK> s = ninf;
                for (int k0 = kf; k0 <= kl; k0 += TILE) {
                    simd<half, DIM * TILE> kh;
                    load(kb, places(k0, none), kh);
                    // the products of all keys and heads side by side: a sum's next addition need not wait for its last
                    simd<float, 16 * TILE> d[H];
                    unroll<DIM / 16>([&](auto j) XE_AI {
                        constexpr int o = 16 * decltype(j)::value;
                        unroll<TILE>([&](auto k) XE_AI {
                            constexpr int kk = decltype(k)::value;
                            simd<float, 16> kf16 = kh.template select<16, 1>(DIM * kk + o);
                            unroll<H>([&](auto h) XE_AI {
                                simd<float, 16> qf = qv[h].template select<16, 1>(o);
                                if constexpr (o == 0) d[h].template select<16, 1>(16 * kk) = qf * kf16;
                                else d[h].template select<16, 1>(16 * kk) = fmadd<16>(qf, kf16, simd<float, 16>(d[h].template select<16, 1>(16 * kk)));
                            });
                        });
                    });
                    unroll<H>([&](auto h) XE_AI {
                        simd<float, TILE> v = sums<TILE>(d[h]) * a.scale;
                        v.merge(simd<float, TILE>(ninf), none);
                        s.template select<TILE, 1>(h * CHUNK + (k0 - c0)) = v;
                    });
                }
                unroll<H>([&](auto h) XE_AI {
                    simd<float, CHUNK> sh = s.template select<CHUNK, 1>(h * CHUNK);
                    const float old = m[h], top = es::hmax<float>(sh), mn = top > old ? top : old;
                    const float f = old == mn ? 1.0f : float(simd<float, 1>(es::exp(simd<float, 1>(old - mn)))[0]);
                    simd<float, CHUNK> e = es::exp(simd<float, CHUNK>(sh - mn));
                    s.template select<CHUNK, 1>(h * CHUNK) = e;
                    simd<float, 16> e16 = e.template select<16, 1>(0) + e.template select<16, 1>(16);
                    l[h] = float(l[h]) * f + sum16(e16);
                    m[h] = mn;
                    acc[h] *= f;
                });
                for (int k0 = kf; k0 <= kl; k0 += TILE) {
                    simd<half, DIM * TILE> vh;
                    load(vb, places(k0, none), vh);
                    simd<float, TILE> e[H];
                    unroll<H>([&](auto h) XE_AI { e[h] = s.template select<TILE, 1>(h * CHUNK + (k0 - c0)); });
                    unroll<TILE>([&](auto k) XE_AI {
                        constexpr int kk = decltype(k)::value;
                        simd<float, DIM> vf = vh.template select<DIM, 1>(DIM * kk);
                        unroll<H>([&](auto h) XE_AI { acc[h] = fmadd<DIM>(vf, simd<float, DIM>(e[h].template replicate_w<DIM, 1>(kk)), acc[h]); });
                    });
                }
            }
        }
        unroll<H>([&](auto h) XE_AI {
            const size_t at = (size_t(t) * a.n_head + h0 + h) * a.splits + run;
            simd<float, 2> ml;
            ml[0] = m[h], ml[1] = l[h];
            es::block_store<float, 2>(a.meta + 2 * at, ml, es::properties{es::alignment<4>});
            unroll<DIM / 128>([&](auto i) XE_AI {
                constexpr int o = 128 * decltype(i)::value;
                es::block_store<float, 128>(a.vals + DIM * at + o, simd<float, 128>(acc[h].template select<128, 1>(o)), es::properties{es::alignment<8>});
            });
        });
    }
};

// Runs' work on the XMX engines, for heads whose keys lie in one piece: a work-group of D / 64 threads takes a run and all H
// heads of a KV head, so a key is read once, not once every two or three heads.  A thread has 64 of a head's values.  The keys
// come transposed by 2D loads, a head's scores are rows of 16 keys, the threads' parts are summed through local memory (as
// AllKernel does for a prompt's batch).  Asking for the next keys ahead made it slower.  Queries and weights as two halves each, the rounded value and the rest.
// The weights go in times WS: of a long context's many small ones (against the largest, 1) halves hold 2^-39 so, not 2^-24.
constexpr float WS = 32768.0f;
template <int H, class F> XE_AI inline void eights(F&& f) {   // f(first row, rows): 8 at a time, then the rest
    unroll<H / 8>([&](auto i) XE_AI { f(std::integral_constant<int, 8 * decltype(i)::value>{}, std::integral_constant<int, 8>{}); });
    if constexpr (H % 8) f(std::integral_constant<int, H / 8 * 8>{}, std::integral_constant<int, H % 8>{});
}
template <bool MAX, int N> XE_AI inline simd<float, N> across(simd<float, 16 * N> v) {   // the sums (or greatest) of rows of 16
    const auto two = [](auto a, auto b) XE_AI { if constexpr (MAX) return es::max<float>(a, b); else return a + b; };
    simd<float, 8 * N> a = two(simd<float, 8 * N>(v.template select<8 * N, 2>(0)), simd<float, 8 * N>(v.template select<8 * N, 2>(1)));
    simd<float, 4 * N> b = two(simd<float, 4 * N>(a.template select<4 * N, 2>(0)), simd<float, 4 * N>(a.template select<4 * N, 2>(1)));
    simd<float, 2 * N> c = two(simd<float, 2 * N>(b.template select<2 * N, 2>(0)), simd<float, 2 * N>(b.template select<2 * N, 2>(1)));
    return two(simd<float, N>(c.template select<N, 2>(0)), simd<float, N>(c.template select<N, 2>(1)));
}
template <int D, int H> struct RunsX {
    static constexpr int W = 64, WGX = D / W, NK = CHUNK, NB = NK / 16, PART = NK * H * 4, SLM = 2 * WGX * PART;
    static constexpr es::properties hints{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        namespace xm = es::xmx;
        es::slm_init<SLM>();
        // a call's rows next to each other: they read the same keys
        const int id = int(it.get_group(0)), u = int(it.get_local_id(0));
        const int t = id % a.rows, g = id / a.rows % a.kv_heads, run = id / a.rows / a.kv_heads;
        const Row w(a, t, D);
        const int b0 = (w.lo / w.span + run) * w.span, end = b0 + w.span - 1;
        const int r0 = w.lo > b0 ? w.lo : b0, r1 = w.hi < end ? w.hi : end;
        constexpr float ninf = -std::numeric_limits<float>::infinity();
        simd<float, H> m = ninf, l = 0.0f;
        simd<float, H * W> o = 0.0f;   // for each 16 of the values: the heads' rows of 16
        if (r0 <= r1) {
            simd<half, H * W> qh, ql;   // laid out as o
            unroll<H>([&](auto h) XE_AI {
                simd<float, W> qf = es::block_load<float, W>(a.q + (size_t(t) * a.n_head + g * H + h) * D + u * W, es::properties{es::alignment<8>});
                simd<half, W> x = qf;
                simd<half, W> y = simd<float, W>(qf - simd<float, W>(x));
                unroll<W / 16>([&](auto d) XE_AI {
                    qh.template select<16, 1>(16 * (H * d + h)) = x.template select<16, 1>(16 * d);
                    ql.template select<16, 1>(16 * (H * d + h)) = y.template select<16, 1>(16 * d);
                });
            });
            const simd<int, 16> iota(0, 1);
            const unsigned sw = unsigned(a.kv_heads * D) * 2 - 1, sh = unsigned(w.hi);   // rows past the last key: zeros
            const int x0 = g * D + u * W;
            uint32_t buf = 0;
            const int first = b0 + (r0 - b0) / NK * NK;
            for (int c0 = first; c0 <= r1; c0 += NK, buf ^= 1) {
                unroll<NB>([&](auto b) XE_AI {
                    simd<float, 16 * H> s = 0.0f;
                    unroll<W / 16>([&](auto d) XE_AI {
                        simd<uint32_t, 128> kt = es::load_2d<uint32_t, 8, 16, 1, true>(reinterpret_cast<const uint32_t*>(a.kc), sw, sh, sw, x0 / 2 + 8 * d, c0 + 16 * b, hints);
                        simd<half, 256> k = kt.template bit_cast_view<half>();
                        eights<H>([&](auto at, auto n) XE_AI {
                            constexpr int N = 16 * decltype(n)::value, A = 16 * decltype(at)::value;
                            simd<float, N> x = s.template select<N, 1>(A);
                            x = xm::dpas<8, N / 16, float>(x, k, simd<half, N>(qh.template select<N, 1>(16 * H * d + A)));
                            s.template select<N, 1>(A) = xm::dpas<8, N / 16, float>(x, k, simd<half, N>(ql.template select<N, 1>(16 * H * d + A)));
                        });
                    });
                    const uint32_t to = (buf * WGX + u) * PART + 64 * H * b;
                    eights<H>([&](auto at, auto n) XE_AI {
                        constexpr int N = 16 * decltype(n)::value, A = 16 * decltype(at)::value;
                        es::slm_block_store<float, N>(to + 4 * A, simd<float, N>(s.template select<N, 1>(A)), es::properties{es::alignment<16>});
                    });
                });
                es::barrier();
                simd<float, 16 * NB * H> s;
                unroll<NB>([&](auto b) XE_AI {
                    eights<H>([&](auto at, auto n) XE_AI {
                        constexpr int N = 16 * decltype(n)::value, A = 16 * decltype(at)::value + 16 * H * decltype(b)::value;
                        const uint32_t from = buf * WGX * PART + 4 * A;
                        simd<float, N> x = es::slm_block_load<float, N>(from, es::properties{es::alignment<16>});
                        unroll<WGX - 1>([&](auto i) XE_AI { x += es::slm_block_load<float, N>(from + (i + 1) * PART, es::properties{es::alignment<16>}); });
                        s.template select<N, 1>(A) = x * a.scale;
                    });
                });
                if (c0 < r0 || c0 + NK - 1 > r1)
                    unroll<NB>([&](auto b) XE_AI {
                        const simd<int, 16> key = iota + (c0 + 16 * b);
                        const es::simd_mask<16> none = (key < r0) | (key > r1);
                        unroll<H>([&](auto h) XE_AI { s.template select<16, 1>(16 * (H * b + h)).merge(simd<float, 16>(ninf), none); });
                    });
                simd<float, 16 * H> x = s.template select<16 * H, 1>(0);
                unroll<NB - 1>([&](auto b) XE_AI { x = es::max<float>(x, simd<float, 16 * H>(s.template select<16 * H, 1>(16 * H * (b + 1)))); });
                const simd<float, H> mn = es::max<float>(m, across<true, H>(x));
                const es::simd_mask<H> up = mn > m;
                if (up.any()) {
                    simd<float, H> keep = 1.0f;
                    keep.merge(es::exp(simd<float, H>(m - mn)), up);
                    l *= keep;
                    unroll<H>([&](auto h) XE_AI {
                        const float f = keep[h];
                        unroll<W / 16>([&](auto d) XE_AI { o.template select<16, 1>(16 * (H * d + h)) *= f; });
                    });
                    m = mn;
                }
                simd<float, 16 * H> e0 = 0.0f;
                unroll<NB>([&](auto b) XE_AI {
                    simd<half, 16 * H> wh, wl;
                    unroll<H>([&](auto h) XE_AI {
                        simd<float, 16> e = es::exp(simd<float, 16>(s.template select<16, 1>(16 * (H * b + h)) - float(m[h])));
                        e0.template select<16, 1>(16 * h) += e;
                        e *= WS;
                        simd<half, 16> eh = e;
                        wh.template select<16, 1>(16 * h) = eh;
                        eh = simd<float, 16>(e - simd<float, 16>(eh));
                        wl.template select<16, 1>(16 * h) = eh;
                    });
                    unroll<W / 32>([&](auto y) XE_AI {
                        simd<half, 512> r = es::load_2d<half, 16, 16, 2, false, true>(a.vc, sw, sh, sw, x0 + 32 * y, c0 + 16 * b, hints);
                        unroll<2>([&](auto z) XE_AI {
                            constexpr int d = 2 * decltype(y)::value + decltype(z)::value;
                            simd<half, 256> v2 = r.template select<256, 1>(256 * z);
                            eights<H>([&](auto at, auto n) XE_AI {
                                constexpr int N = 16 * decltype(n)::value, A = 16 * decltype(at)::value;
                                simd<float, N> x = o.template select<N, 1>(16 * H * d + A);
                                x = xm::dpas<8, N / 16, float>(x, v2, simd<half, N>(wh.template select<N, 1>(A)));
                                o.template select<N, 1>(16 * H * d + A) = xm::dpas<8, N / 16, float>(x, v2, simd<half, N>(wl.template select<N, 1>(A)));
                            });
                        });
                    });
                });
                l += across<false, H>(e0);
            }
        }
        unroll<H>([&](auto h) XE_AI {
            const size_t at = (size_t(t) * a.n_head + g * H + h) * a.splits + run;
            if (u == 0) {
                simd<float, 2> ml;
                ml[0] = m[h], ml[1] = l[h];
                es::block_store<float, 2>(a.meta + 2 * at, ml, es::properties{es::alignment<4>});
            }
            simd<float, W> v;
            unroll<W / 16>([&](auto d) XE_AI { v.template select<16, 1>(16 * d) = o.template select<16, 1>(16 * (H * d + h)); });
            v *= 1.0f / WS;
            es::block_store<float, W>(a.vals + D * at + u * W, v, es::properties{es::alignment<8>});
        });
    }
};

// a head's runs merged, 64 values a thread
template <int DIM> struct Join {
    static constexpr int N = 64, R = 8;
    Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        const int id = int(it.get_global_id(0));
        if (id >= a.rows * a.n_head * (DIM / N)) return;
        const int th = id / (DIM / N), part = id % (DIM / N) * N;
        const float* meta = a.meta + size_t(2) * th * a.splits;
        const float* vals = a.vals + size_t(DIM) * th * a.splits + part;
        constexpr float ninf = -std::numeric_limits<float>::infinity();
        const Row w(a, th / a.n_head, DIM);
        const int runs = w.hi / w.span - w.lo / w.span + 1, used = runs < a.splits ? runs : a.splits;
        const simd<int, R> iota(0, 1);
        const auto metas = [&](int r, simd<float, R>& m, simd<float, R>& l) XE_AI {   // runs r .. r + R - 1
            simd<float, 2 * R> v = es::block_load<float, 2 * R>(meta + 2 * r, es::properties{es::alignment<4>});
            m = v.template select<R, 2>(0), l = v.template select<R, 2>(1);
            es::simd_mask<R> past = iota + r >= used;
            m.merge(simd<float, R>(ninf), past), l.merge(simd<float, R>(0.0f), past);
        };
        simd<float, R> m, l;
        float mx = ninf;
        for (int r = 0; r < used; r += R) {
            unroll<R>([&](auto u) XE_AI { if (r + int(u) < used) fetch<64>(vals + size_t(r + int(u)) * DIM); });
            metas(r, m, l);
            const float top = es::hmax<float>(m);
            mx = top > mx ? top : mx;
        }
        simd<float, N> acc = 0.0f;
        float sum = 0.0f;
        for (int r = 0; r < used; r += R) {
            metas(r, m, l);
            simd<float, R> e = es::exp(simd<float, R>(m - mx));
            l *= e;
            simd<float, N * R> v;
            unroll<R>([&](auto u) XE_AI {
                v.template select<N, 1>(N * u) = es::block_load<float, N>(vals + size_t(r + int(u) < used ? r + int(u) : r) * DIM, es::properties{es::alignment<4>});
            });
            unroll<R>([&](auto u) XE_AI {
                sum += float(l[int(u)]);
                acc = fmadd<N>(v.template select<N, 1>(N * u), simd<float, N>(e.template replicate_w<N, 1>(decltype(u)::value)), acc);
            });
        }
        es::block_store<float, N>(a.out + size_t(th) * DIM + part, simd<float, N>(acc / sum), es::properties{es::alignment<4>});
    }
};

template <int DIM, int H, bool X = false> void launch(sycl::queue& q, const Args& a) {
    const auto range = [](size_t n) { return sycl::nd_range<1>((n + WG - 1) / WG * WG, WG); };
    if constexpr (X) {
        using K = RunsX<DIM, H>;
        q.parallel_for(sycl::nd_range<1>(size_t(a.rows) * a.kv_heads * a.splits * K::WGX, K::WGX),
                       sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                       [k = K{a}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    } else {
        q.parallel_for(range(size_t(a.rows) * (a.n_head / H) * a.splits), [k = Runs<DIM, H>{a}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    }
    q.parallel_for(range(size_t(a.rows) * a.n_head * (DIM / Join<DIM>::N)), [k = Join<DIM>{a}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
}
bool aligned(const void* p, size_t n) { return reinterpret_cast<uintptr_t>(p) % n == 0; }
}  // namespace

bool& attend_on() {
    static bool v = [] {
        const char* e = std::getenv("STRATA_SYCL_XE2_ATTN");
        return !(e && e[0] == '0');
    }();
    return v;
}

bool attend(sycl::queue& q, int dim, const float* query, const uint16_t* kc, const uint16_t* vc, long long pos, int rows,
               float* score, size_t cap, float* out, int n_head, int kv_heads, float scale, int window, int ring,
               bool whole, const long long* at, long long keys) {
    if ((dim != 128 && dim != 256) || !attend_on() || !score || rows < 1 || keys < 1 || n_head % kv_heads) return false;
    const int per = n_head / kv_heads;
    if (!aligned(query, 8) || !aligned(kc, 8) || !aligned(vc, 8) || !aligned(score, 8) || !aligned(out, 4)) return false;
    if (xe::detect_intel_gen(q.get_device()) != xe_caps::IntelGpuGen::Battlemage) return false;
    if (keys > (1 << 30) || pos > (1 << 30)) return false;
    Args a{};
    // the most runs a row of up to n keys has; one more where a window may begin inside a run
    const int n = int(window > 0 ? std::min<long long>(window, keys) : keys), slide = window > 0 && (at || pos + rows > window);
    if (ring > 0 && ring < span_of(n, dim)) return false;
    a.splits = 0;
    for (int m = std::min(n, 1024);; m = std::min<long long>(n, 2LL * m)) {
        a.splits = std::max(a.splits, (m + span_of(m, dim) - 1) / span_of(m, dim) + slide);
        if (m == n) break;
    }
    const size_t row = size_t(n_head) * a.splits * (dim + 2);
    if (cap < row + 32) return false;
    const int piece = int(std::min<size_t>(size_t(rows), (cap - 32) / row));
    a.kc = reinterpret_cast<const half*>(kc), a.vc = reinterpret_cast<const half*>(vc);
    a.at = at, a.pos = pos, a.all = rows, a.n_head = n_head, a.kv_heads = kv_heads;
    a.window = window, a.ring = ring, a.scale = scale, a.whole = whole;
    static const bool xmx_on = [] {   // STRATA_SYCL_RUNS_XMX=0: a few tokens' attention over all keys without the XMX engines
        const char* e = std::getenv("STRATA_SYCL_RUNS_XMX");
        return !(e && e[0] == '0');
    }();
    const bool xmx = xmx_on && ring == 0 && per == (dim == 256 ? 8 : 12) && aligned(kc, 64) && aligned(vc, 64) && keys < (1 << 24);
    for (int first = 0; first < rows; first += piece) {
        a.first = first, a.rows = std::min(piece, rows - first);
        a.q = query + size_t(first) * n_head * dim, a.out = out + size_t(first) * n_head * dim;
        a.vals = score, a.meta = score + size_t(a.rows) * n_head * a.splits * dim;
        if (xmx && dim == 256) {
            launch<256, 8, true>(q, a);
        } else if (xmx) {
            launch<128, 12, true>(q, a);
        } else if (dim == 256) {
            if (per % 2 == 0) launch<256, 2>(q, a);
            else launch<256, 1>(q, a);
        } else if (per % 3 == 0) launch<128, 3>(q, a);
        else if (per % 4 == 0) launch<128, 4>(q, a);
        else if (per % 2 == 0) launch<128, 2>(q, a);
        else launch<128, 1>(q, a);
    }
    return true;
}

// ---- a prompt batch's attention over selected keys (bienenelfe.cpp's bie_attend()) or a sliding window, on the XMX engines
//
// A thread takes a token and a KV head: 16 keys at a time it loads their rows once for the 12 heads that read them,
// forms the scores as K (16 keys x 128 halves) times the queries and adds W^T (the weights) times V to float sums.  Queries
// and weights go in as two halves each, the rounded value and the rest: with the first alone the outputs were off by up to
// 5e-4, with both by 3e-6 as bie_attend()'s.  A running maximum a head as there.
namespace {
// The weights' sum in three steps: 16 keys', LN of those, all.  Added one by one to a sum near 1, thousands of weights below
// its last bit were lost (9,000 keys: the outputs up to 3.5e-5 off, now 3e-6).
constexpr int LN = 64;
constexpr int BH = 12, BK = 16, BD = 128, BWG = 4;   // heads a KV head, keys at a time, values a head, threads a group
template <bool WIN> struct BatchKernel {   // WIN: the last `window` keys, in a ring of `ring` rows (0: none), sel unused
    const float* q;
    const half *kc, *vc;
    const int32_t* sel;
    float* out;
    int sel_stride, n_head, kv_heads, sink, recent, pos, units, window, ring;
    float scale;
    static constexpr int LO = 16 * BD * 2;   // bytes of a thread's queries' rests, in local memory
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        namespace xm = es::xmx;
        es::slm_init<BWG * LO>();
        const uint32_t lo_at = uint32_t(it.get_local_id(0)) * LO;
        const int id = int(it.get_global_id(0));
        if (id >= units) return;
        const int t = id / kv_heads, g = id % kv_heads, p = pos + t, width = kv_heads * BD;
        const int32_t* sl = nullptr;
        // the keys in their order: the first ns, the cnt selected ones, the nr from r0
        int cnt = 0, ns = 0, r0 = 0, nr = 0;
        if constexpr (WIN) {
            r0 = p >= window ? p - window + 1 : 0, nr = p - r0 + 1;
            if (ring > 0) r0 %= ring;
        } else {
            sl = sel + size_t(t) * sel_stride;
            cnt = int(simd<int, 1>(es::block_load<int, 1>(sl))[0]);
            ns = sink < p + 1 ? sink : p + 1, r0 = sink > p - recent + 1 ? sink : p - recent + 1, nr = p - r0 + 1 > 0 ? p - r0 + 1 : 0;
        }
        const int all = ns + cnt + nr;
        // the queries, a head a lane: 8 pairs of values by 16 lanes for each 16 values
        simd<int, 16 * BD / 2> qb = 0, qlo = 0;
        const size_t row = (size_t(t) * n_head + size_t(g) * BH) * BD;
        unroll<BH>([&](auto h) XE_AI {
            const simd<float, BD> qf = load_row<BD>(q + row + h * BD);
            simd<half, BD> qh = qf;
            qb.template select<BD / 2, 16>(h) = qh.template bit_cast_view<int>();
            qh = simd<float, BD>(qf - simd<float, BD>(qh));
            qlo.template select<BD / 2, 16>(h) = qh.template bit_cast_view<int>();
        });
        unroll<BD / 16>([&](auto d) XE_AI {
            es::slm_block_store<int, 128>(lo_at + 512 * d, simd<int, 128>(qlo.template select<128, 1>(128 * d)), es::properties{es::alignment<16>});
        });
        constexpr float ninf = -std::numeric_limits<float>::infinity();
        simd<float, 16> m = ninf, l = 0.0f, l1 = 0.0f;
        simd<float, 8 * BD> o8 = 0.0f;   // 16 values by 16, heads 0 to 7
        simd<float, 4 * BD> o4 = 0.0f;   // and 8 to 11
        const simd<int, BK> iota(0, 1);
        const auto *kb = kc + size_t(g) * BD, *vb = vc + size_t(g) * BD;
        // WIN: 16 keys' rows lie one below the other but at the ring's end: two blocks of 16 values by 16 keys a 2D load, the
        // values as the dpas takes them, two keys' side by side
        constexpr es::properties hints{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
        const unsigned sw = unsigned(width) * 2 - 1, sh = unsigned(ring > 0 ? ring : p + 1) - 1;
        for (int a0 = 0; a0 < all; a0 += BK) {
            simd<int, BK> a = iota + a0;
            const es::simd_mask<BK> none = a >= all;
            a.merge(simd<int, BK>(all - 1), none);
            simd<int, BK> key = a;
            if constexpr (WIN) {
                key += r0;
                if (ring > 0) key.merge(key - ring, key >= ring);   // a window is no longer than the ring
            } else {
                const es::simd_mask<BK> late = a >= ns + cnt, chosen = (a >= ns) & (a < ns + cnt);
                key.merge(a - (ns + cnt) + r0, late);
                if (chosen.any()) {
                    simd<int, BK> at = a - ns;
                    at.merge(simd<int, BK>(0), !chosen);
                    key.merge(es::gather<int, BK>(sl + 1, simd<uint32_t, BK>(at * 4)), chosen);
                }
            }
            simd<half, BK * BD> r;
            const int y0 = int(key[0]);
            const bool block = WIN && a0 + BK <= all && int(key[BK - 1]) == y0 + BK - 1;
            if (block) {
                unroll<BD / 32>([&](auto e) XE_AI {
                    r.template select<512, 1>(512 * e) = es::load_2d<half, 16, 16, 2>(kc, sw, sh, sw, g * BD + 32 * e, y0, hints);
                });
            } else {
                // the values are asked for with the keys, and used after them
                unroll<BK>([&](auto k) XE_AI { fetch<BD / 2>(vb + size_t(unsigned(int(key[k]))) * width); });
                unroll<BK>([&](auto k) XE_AI {
                    const auto* at = kb + size_t(unsigned(int(key[k]))) * width;
                    if constexpr (WIN) {
                        simd<half, BD> x = load_row<BD>(at);
                        unroll<BD / 16>([&](auto d) XE_AI { r.template select<16, 1>(256 * d + 16 * k) = x.template select<16, 1>(16 * d); });
                    } else {
                        r.template select<BD, 1>(BD * k) = load_row<BD>(at);
                    }
                });
            }
            simd<float, 256> s = 0.0f;   // a key's 16 lanes
            unroll<BD / 16>([&](auto d) XE_AI {
                const simd<half, 256> b = qb.template bit_cast_view<half>().template select<256, 1>(256 * d);
                simd<int, 128> rest = es::slm_block_load<int, 128>(lo_at + 512 * d, es::properties{es::alignment<16>});
                const simd<half, 256> bl = rest.template bit_cast_view<half>();
                unroll<2>([&](auto u) XE_AI {
                    simd<half, 128> ka;
                    if constexpr (WIN) ka = r.template select<128, 1>(256 * d + 128 * u);
                    else ka = r.template replicate_vs_w_hs<8, BD, 16, 1>(8 * BD * u + 16 * d);
                    s.template select<128, 1>(128 * u) = xm::dpas<8, 8, float>(simd<float, 128>(s.template select<128, 1>(128 * u)), b, ka);
                    s.template select<128, 1>(128 * u) = xm::dpas<8, 8, float>(simd<float, 128>(s.template select<128, 1>(128 * u)), bl, ka);
                });
            });
            s *= scale;
            if (none.any()) unroll<BK>([&](auto k) XE_AI { s.template select<16, 1>(16 * k).merge(simd<float, 16>(ninf), es::simd_mask<16>(none[k])); });
            simd<float, 128> x8 = es::max<float>(simd<float, 128>(s.template select<128, 1>(0)), simd<float, 128>(s.template select<128, 1>(128)));
            simd<float, 64> x4 = es::max<float>(simd<float, 64>(x8.template select<64, 1>(0)), simd<float, 64>(x8.template select<64, 1>(64)));
            simd<float, 32> x2 = es::max<float>(simd<float, 32>(x4.template select<32, 1>(0)), simd<float, 32>(x4.template select<32, 1>(32)));
            simd<float, 16> mn = es::max<float>(simd<float, 16>(x2.template select<16, 1>(0)), simd<float, 16>(x2.template select<16, 1>(16)));
            mn = es::max<float>(mn, m);
            const es::simd_mask<16> up = mn > m;
            if (up.any()) {
                simd<float, 16> keep = 1.0f;
                keep.merge(es::exp(simd<float, 16>(m - mn)), up);
                l *= keep, l1 *= keep;
                unroll<BD / 16>([&](auto d) XE_AI {
                    unroll<8>([&](auto h) XE_AI { o8.template select<16, 1>(128 * d + 16 * h) *= float(keep[h]); });
                    unroll<4>([&](auto h) XE_AI { o4.template select<16, 1>(64 * d + 16 * h) *= float(keep[8 + h]); });
                });
                m = mn;
            }
            simd<half, BH * BK> w, wl;   // a head's 16 weights, and their rests
            simd<float, 16> l0 = 0.0f;
            unroll<BK>([&](auto k) XE_AI {
                simd<float, 16> e = es::exp(simd<float, 16>(s.template select<16, 1>(16 * k) - m));
                l0 += e;
                e *= WS;
                simd<half, 16> eh = e;
                w.template select<BH, BK>(k) = eh.template select<BH, 1>(0);
                eh = simd<float, 16>(e - simd<float, 16>(eh));
                wl.template select<BH, BK>(k) = eh.template select<BH, 1>(0);
            });
            l1 += l0;
            if ((a0 / BK) % LN == LN - 1) l += l1, l1 = 0.0f;
            if (block) {
                unroll<BD / 32>([&](auto e) XE_AI {
                    r.template select<512, 1>(512 * e) = es::load_2d<half, 16, 16, 2, false, true>(vc, sw, sh, sw, g * BD + 32 * e, y0, hints);
                });
            } else {
                unroll<BK>([&](auto k) XE_AI {
                    const auto* at = vb + size_t(unsigned(int(key[k]))) * width;
                    if constexpr (WIN) {
                        simd<half, BD> x = load_row<BD>(at);
                        unroll<BD / 16>([&](auto d) XE_AI { r.template select<16, 2>(256 * d + 32 * (k / 2) + k % 2) = x.template select<16, 1>(16 * d); });
                    } else {
                        r.template select<BD, 1>(BD * k) = load_row<BD>(at);
                    }
                });
            }
            unroll<BD / 16>([&](auto d) XE_AI {
                simd<half, 256> b;   // two keys' values side by side
                if constexpr (WIN) b = r.template select<256, 1>(256 * d);
                else unroll<8>([&](auto y) XE_AI {
                    b.template select<16, 2>(32 * y) = r.template select<16, 1>(2 * y * BD + 16 * d);
                    b.template select<16, 2>(32 * y + 1) = r.template select<16, 1>((2 * y + 1) * BD + 16 * d);
                });
                o8.template select<128, 1>(128 * d) = xm::dpas<8, 8, float>(simd<float, 128>(o8.template select<128, 1>(128 * d)), b, simd<half, 128>(w.template select<128, 1>(0)));
                o8.template select<128, 1>(128 * d) = xm::dpas<8, 8, float>(simd<float, 128>(o8.template select<128, 1>(128 * d)), b, simd<half, 128>(wl.template select<128, 1>(0)));
                o4.template select<64, 1>(64 * d) = xm::dpas<8, 4, float>(simd<float, 64>(o4.template select<64, 1>(64 * d)), b, simd<half, 64>(w.template select<64, 1>(128)));
                o4.template select<64, 1>(64 * d) = xm::dpas<8, 4, float>(simd<float, 64>(o4.template select<64, 1>(64 * d)), b, simd<half, 64>(wl.template select<64, 1>(128)));
            });
        }
        l += l1;
        const simd<float, 16> inv = (1.0f / WS) / l;   // at least one key: the token's own
        unroll<BH>([&](auto h) XE_AI {
            simd<float, BD> v;
            unroll<BD / 16>([&](auto d) XE_AI {
                if constexpr (decltype(h)::value < 8) v.template select<16, 1>(16 * d) = o8.template select<16, 1>(128 * d + 16 * h);
                else v.template select<16, 1>(16 * d) = o4.template select<16, 1>(64 * d + 16 * (h - 8));
            });
            v *= float(inv[h]);
            es::block_store<float, BD>(out + row + h * BD, v, es::properties{es::alignment<8>});
        });
    }
};
}  // namespace

namespace {
bool batch_fits(sycl::queue& q, const float* qv, const uint16_t* kc, const uint16_t* vc, const float* out, int dim, int n_head, int kv_heads,
                long long pos, int rows) {
    return dim == BD && kv_heads >= 1 && n_head == BH * kv_heads && rows >= 1 && pos >= 0 && pos + rows <= (1ll << 30) && aligned(qv, 8) &&
           aligned(kc, 8) && aligned(vc, 8) && aligned(out, 8) && poly::xe::detect_intel_gen(q.get_device()) == poly::xe_caps::IntelGpuGen::Battlemage;
}
template <bool WIN> void batch_launch(sycl::queue& q, const BatchKernel<WIN>& k) {
    q.parallel_for(sycl::nd_range<1>(size_t(k.units + BWG - 1) / BWG * BWG, BWG),
                   sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                   [k](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
}
}  // namespace

bool bie_batch(sycl::queue& q, const float* qv, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int sel_stride, float* out,
               float scale, int dim, int n_head, int kv_heads, int sink, int recent, long long pos, int rows) {
    static const bool on = [] {   // STRATA_SYCL_BIE_XMX=0: a batch's attention over selected keys as a few tokens' is
        const char* v = std::getenv("STRATA_SYCL_BIE_XMX");
        return !(v && v[0] == '0');
    }();
    if (!on || !aligned(sel, 4) || !batch_fits(q, qv, kc, vc, out, dim, n_head, kv_heads, pos, rows)) return false;
    batch_launch(q, BatchKernel<false>{qv, reinterpret_cast<const half*>(kc), reinterpret_cast<const half*>(vc), sel, out, sel_stride, n_head,
                                       kv_heads, sink, recent, int(pos), rows * kv_heads, 0, 0, scale});
    return true;
}

bool window_batch(sycl::queue& q, const float* qv, const uint16_t* kc, const uint16_t* vc, float* out, float scale, int dim, int n_head,
                  int kv_heads, int window, int ring, long long pos, int rows) {
    static const bool on = [] {   // STRATA_SYCL_WINDOW_XMX=0: a batch's attention in a sliding window as a few tokens' is
        const char* v = std::getenv("STRATA_SYCL_WINDOW_XMX");
        return !(v && v[0] == '0');
    }();
    if (!on || window < 1 || (ring > 0 && ring < window) || !aligned(kc, 64) || !aligned(vc, 64) || pos + rows > (1 << 24) || !batch_fits(q, qv, kc, vc, out, dim, n_head, kv_heads, pos, rows)) return false;
    batch_launch(q, BatchKernel<true>{qv, reinterpret_cast<const half*>(kc), reinterpret_cast<const half*>(vc), nullptr, out, 0, n_head,
                                      kv_heads, 0, 0, int(pos), rows * kv_heads, window, ring, scale});
    return true;
}

// ---- a prompt batch's attention over NemoChonk's selected keys (nemochonk_kernels.cpp's attend()), on the XMX engines
//
// All 16 heads of a token read the same keys (one KV head of 256 values).  A work-group of four threads takes a token,
// a thread 64 of the 256 values: it forms its part of the scores of NK keys for the 16 heads, the parts are summed
// through local memory, and each thread adds the weighted values of its 64.  So a key's row is read once, not once a
// head.  Queries and weights as two halves each, as in BatchKernel.
namespace {
template <int NK> struct SelKernel {   // NK keys between two barriers
    const float* q;
    const half *kc, *vc;
    const int32_t* sel;
    float* out;
    int sel_stride, top_k, dense_rows, pos;
    float scale;
    static constexpr int H = 16, D = 256, WG = 4, W = D / WG, NB = NK / 16;
    static constexpr int PART = NK * H * 4, SLM = 2 * WG * PART;   // two buffers in turn: a thread may be a step ahead
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        namespace xm = es::xmx;
        es::slm_init<SLM>();
        const int t = int(it.get_group(0)), u = int(it.get_local_id(0));
        const int at = pos + t;
        const bool dense = t < dense_rows;
        const int all = dense ? at + 1 : top_k;
        const int32_t* sl = sel + size_t(t) * sel_stride;
        // the queries, a head a lane: pairs of values by 16 lanes
        simd<int, 16 * W / 2> qb, qlo;
        const auto lane_at = [&](auto h) XE_AI { return (size_t(t) * H + size_t(h)) * D + size_t(u) * W; };
        unroll<H>([&](auto h) XE_AI {
            const simd<float, W> qf = es::block_load<float, W>(q + lane_at(h), es::properties{es::alignment<8>});
            simd<half, W> qh = qf;
            qb.template select<W / 2, 16>(h) = qh.template bit_cast_view<int>();
            qh = simd<float, W>(qf - simd<float, W>(qh));
            qlo.template select<W / 2, 16>(h) = qh.template bit_cast_view<int>();
        });
        constexpr float ninf = -std::numeric_limits<float>::infinity();
        simd<float, 16> m = ninf, l = 0.0f, l1 = 0.0f;
        simd<float, 16 * W> o = 0.0f;   // for each 16 of the values: the 16 heads' rows of 16
        const simd<int, 16> iota(0, 1);
        const half *kb = kc + u * W, *vb = vc + u * W;
        auto rows16 = [&](const half* p, simd<int, 16> key) XE_AI {
            simd<half, 16 * W> r;
            unroll<16>([&](auto k) XE_AI {
                r.template select<W, 1>(W * k) = es::block_load<half, W>(p + size_t(unsigned(int(key[k]))) * D, es::properties{es::alignment<8>});
            });
            return r;
        };
        uint32_t buf = 0;
        for (int a0 = 0; a0 < all; a0 += NK, buf ^= 1) {
            simd<int, NK> keys;   // -1: none
            unroll<NB>([&](auto b) XE_AI {
                const simd<int, 16> a = iota + (a0 + 16 * b);
                simd<int, 16> key = a;
                es::simd_mask<16> none = a >= all;
                if (!dense) {
                    if (a0 + 16 * b + 16 <= all) {
                        key = es::block_load<int, 16>(sl + a0 + 16 * b, es::properties{es::alignment<4>});
                    } else {
                        simd<int, 16> i = a;
                        i.merge(simd<int, 16>(0), none);
                        key = es::gather<int, 16>(sl, simd<uint32_t, 16>(i * 4));
                    }
                    none = none | (key < 0) | (key > at);
                }
                key.merge(simd<int, 16>(-1), none);
                keys.template select<16, 1>(16 * b) = key;
                const simd<int, 16> k0 = es::max<int>(key, simd<int, 16>(0));
                unroll<16>([&](auto k) XE_AI { fetch<W / 2>(vb + size_t(unsigned(int(k0[k]))) * D); });
                simd<half, 16 * W> r = rows16(kb, k0);
                simd<float, 256> s = 0.0f;   // a key's 16 heads
                unroll<W / 16>([&](auto d) XE_AI {
                    const simd<half, 256> qh = qb.template bit_cast_view<half>().template select<256, 1>(256 * d);
                    const simd<half, 256> ql = qlo.template bit_cast_view<half>().template select<256, 1>(256 * d);
                    unroll<2>([&](auto v) XE_AI {
                        const simd<half, 128> ka = r.template replicate_vs_w_hs<8, W, 16, 1>(8 * W * v + 16 * d);
                        s.template select<128, 1>(128 * v) = xm::dpas<8, 8, float>(simd<float, 128>(s.template select<128, 1>(128 * v)), qh, ka);
                        s.template select<128, 1>(128 * v) = xm::dpas<8, 8, float>(simd<float, 128>(s.template select<128, 1>(128 * v)), ql, ka);
                    });
                });
                const uint32_t to = (buf * WG + u) * PART + 1024 * b;
                unroll<2>([&](auto v) XE_AI {
                    es::slm_block_store<float, 128>(to + 512 * v, simd<float, 128>(s.template select<128, 1>(128 * v)), es::properties{es::alignment<16>});
                });
            });
            es::barrier();
            simd<float, 16 * NK> s;
            simd<float, 16> mn = m;
            unroll<NB>([&](auto b) XE_AI {
                unroll<2>([&](auto v) XE_AI {
                    const uint32_t from = buf * WG * PART + 1024 * b + 512 * v;
                    simd<float, 128> x = es::slm_block_load<float, 128>(from, es::properties{es::alignment<16>});
                    unroll<WG - 1>([&](auto w) XE_AI { x += es::slm_block_load<float, 128>(from + (w + 1) * PART, es::properties{es::alignment<16>}); });
                    x *= scale;
                    unroll<8>([&](auto k) XE_AI {
                        const int kk = 16 * b + 8 * v + k;
                        x.template select<16, 1>(16 * k).merge(simd<float, 16>(ninf), es::simd_mask<16>(int(keys[kk]) < 0));
                        mn = es::max<float>(mn, simd<float, 16>(x.template select<16, 1>(16 * k)));
                    });
                    s.template select<128, 1>(256 * b + 128 * v) = x;
                });
            });
            const es::simd_mask<16> up = mn > m;
            if (up.any()) {
                simd<float, 16> keep = 1.0f;
                keep.merge(es::exp(simd<float, 16>(m - mn)), up);
                l *= keep, l1 *= keep;
                unroll<16>([&](auto h) XE_AI {
                    const float f = keep[h];
                    unroll<W / 16>([&](auto d) XE_AI { o.template select<16, 1>(256 * d + 16 * h) *= f; });
                });
                m = mn;
            }
            const simd<float, 16> top = es::max<float>(m, simd<float, 16>(std::numeric_limits<float>::lowest()));   // no key so far: weights 0
            unroll<NB>([&](auto b) XE_AI {
                simd<half, 256> w, wl;   // a head's 16 weights, and their rests
                simd<float, 16> l0 = 0.0f;
                unroll<16>([&](auto k) XE_AI {
                    simd<float, 16> e = es::exp(simd<float, 16>(s.template select<16, 1>(256 * b + 16 * k) - top));
                    l0 += e;
                    e *= WS;
                    simd<half, 16> eh = e;
                    w.template select<16, 16>(k) = eh;
                    eh = simd<float, 16>(e - simd<float, 16>(eh));
                    wl.template select<16, 16>(k) = eh;
                });
                l1 += l0;
                simd<half, 16 * W> r = rows16(vb, es::max<int>(simd<int, 16>(keys.template select<16, 1>(16 * b)), simd<int, 16>(0)));
                unroll<W / 16>([&](auto d) XE_AI {
                    simd<half, 256> v2;   // two keys' values side by side
                    unroll<8>([&](auto y) XE_AI {
                        v2.template select<16, 2>(32 * y) = r.template select<16, 1>(2 * y * W + 16 * d);
                        v2.template select<16, 2>(32 * y + 1) = r.template select<16, 1>((2 * y + 1) * W + 16 * d);
                    });
                    unroll<2>([&](auto g) XE_AI {
                        simd<float, 128> x = o.template select<128, 1>(256 * d + 128 * g);
                        x = xm::dpas<8, 8, float>(x, v2, simd<half, 128>(w.template select<128, 1>(128 * g)));
                        o.template select<128, 1>(256 * d + 128 * g) = xm::dpas<8, 8, float>(x, v2, simd<half, 128>(wl.template select<128, 1>(128 * g)));
                    });
                });
            });
            if ((a0 / NK) % LN == LN - 1) l += l1, l1 = 0.0f;
        }
        l += l1;
        simd<float, 16> inv = 0.0f;
        inv.merge((1.0f / WS) / l, l > 0.0f);
        unroll<H>([&](auto h) XE_AI {
            simd<float, W> v;
            unroll<W / 16>([&](auto d) XE_AI { v.template select<16, 1>(16 * d) = o.template select<16, 1>(256 * d + 16 * h); });
            v *= float(inv[h]);
            es::block_store<float, W>(out + lane_at(h), v, es::properties{es::alignment<8>});
        });
    }
};
}  // namespace

bool sel_batch(sycl::queue& q, const float* qv, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int sel_stride, int top_k,
               int dense_rows, long long pos, int rows, int n_head, int dim, float scale, float* out) {
    static const bool on = [] {   // STRATA_SYCL_SEL_XMX=0: a batch's attention over selected keys a head at a time
        const char* v = std::getenv("STRATA_SYCL_SEL_XMX");
        return !(v && v[0] == '0');
    }();
    if (!on || dim != 256 || n_head != 16 || rows < 1 || pos < 0 || pos + rows > (1ll << 30) || (dense_rows < rows && (!sel || top_k < 1)) ||
        !aligned(qv, 8) || !aligned(kc, 8) || !aligned(vc, 8) || !aligned(sel, 4) || !aligned(out, 8) ||
        poly::xe::detect_intel_gen(q.get_device()) != poly::xe_caps::IntelGpuGen::Battlemage)
        return false;
    using K = SelKernel<32>;
    const K k{qv, reinterpret_cast<const half*>(kc), reinterpret_cast<const half*>(vc), sel, out, sel_stride, top_k, dense_rows, int(pos), scale};
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * K::WG, K::WG),
                   sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                   [k](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    return true;
}

// ---- a prompt batch's attention over all keys up to each token's own, 8 heads of 256 values a KV head (Qwen3.5's)
//
// A work-group of four threads takes two tokens next to each other and a KV head: 16 rows of queries, a thread 64 of the 256
// values.  The keys come transposed by 2D loads (a key a lane, pairs of its values one below the other), so the scores are a
// row of 16 keys a query, as the weights must be for the product with the values: nothing is turned round in registers, which
// took most of the time of a first version.  The parts of NK keys' scores are summed through local memory.  Queries and
// weights as two halves each, as in BatchKernel.
namespace {
template <int NK> struct AllKernel {   // NK keys between two barriers
    const float* q;
    const half *kc, *vc;
    float* out;
    int pos, rows, kv_heads;
    float scale;
    static constexpr int H = 16, D = 256, WG = 4, W = D / WG, NB = NK / 16;
    static constexpr int PART = NK * H * 4, SLM = 2 * WG * PART;   // two buffers in turn: a thread may be a step ahead
    static constexpr es::properties hints{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        namespace xm = es::xmx;
        es::slm_init<SLM>();
        const int id = int(it.get_group(0)), u = int(it.get_local_id(0)), t = id / kv_heads * 2, g = id % kv_heads, width = kv_heads * D;
        const bool pair = t + 1 < rows;   // else rows 8 to 15 repeat the last token's and are not written
        const int own = pos + t, all = own + (pair ? 2 : 1);
        const size_t row = (size_t(t) * 8 * kv_heads + size_t(g) * 8) * D + size_t(u) * W, second = pair ? size_t(8) * kv_heads * D : 0;
        const auto row_at = [&](auto h) XE_AI { return row + (decltype(h)::value < 8 ? size_t(0) : second) + size_t(h % 8) * D; };
        simd<half, 16 * W> qh, ql;   // for each 16 of the values: the 16 queries' rows of 16, and their rests
        unroll<H>([&](auto h) XE_AI {
            simd<float, W> qf = es::block_load<float, W>(q + row_at(h), es::properties{es::alignment<8>});
            simd<half, W> a = qf;
            simd<half, W> b = simd<float, W>(qf - simd<float, W>(a));
            unroll<W / 16>([&](auto d) XE_AI {
                qh.template select<16, 1>(256 * d + 16 * h) = a.template select<16, 1>(16 * d);
                ql.template select<16, 1>(256 * d + 16 * h) = b.template select<16, 1>(16 * d);
            });
        });
        constexpr float ninf = -std::numeric_limits<float>::infinity();
        simd<float, 16> m = ninf, l = 0.0f, l1 = 0.0f;
        simd<float, 16 * W> o = 0.0f;   // for each 16 of the values: the 16 heads' rows of 16
        const simd<int, 16> iota(0, 1);
        const unsigned sw = unsigned(width) * 2 - 1, sh = unsigned(all) - 1;   // rows past the last key: zeros
        const int x0 = g * D + u * W;
        uint32_t buf = 0;
        for (int a0 = 0; a0 < all; a0 += NK, buf ^= 1) {
            unroll<NB>([&](auto b) XE_AI {
                simd<float, 256> s = 0.0f;   // a head's 16 keys
                unroll<W / 16>([&](auto d) XE_AI {
                    simd<uint32_t, 128> kt = es::load_2d<uint32_t, 8, 16, 1, true>(reinterpret_cast<const uint32_t*>(kc), sw, sh, sw, x0 / 2 + 8 * d, a0 + 16 * b, hints);
                    simd<half, 256> k = kt.template bit_cast_view<half>();
                    unroll<2>([&](auto v) XE_AI {
                        simd<float, 128> x = s.template select<128, 1>(128 * v);
                        x = xm::dpas<8, 8, float>(x, k, simd<half, 128>(qh.template select<128, 1>(256 * d + 128 * v)));
                        s.template select<128, 1>(128 * v) = xm::dpas<8, 8, float>(x, k, simd<half, 128>(ql.template select<128, 1>(256 * d + 128 * v)));
                    });
                });
                const uint32_t to = (buf * WG + u) * PART + 1024 * b;
                unroll<2>([&](auto v) XE_AI {
                    es::slm_block_store<float, 128>(to + 512 * v, simd<float, 128>(s.template select<128, 1>(128 * v)), es::properties{es::alignment<16>});
                });
            });
            es::barrier();
            simd<float, 16 * NK> s;
            unroll<2 * NB>([&](auto v) XE_AI {
                const uint32_t from = buf * WG * PART + 512 * v;
                simd<float, 128> x = es::slm_block_load<float, 128>(from, es::properties{es::alignment<16>});
                unroll<WG - 1>([&](auto w) XE_AI { x += es::slm_block_load<float, 128>(from + (w + 1) * PART, es::properties{es::alignment<16>}); });
                s.template select<128, 1>(128 * v) = x * scale;
            });
            if (a0 + NK > own + 1)   // keys past a token's own
                unroll<NB>([&](auto b) XE_AI {
                    const simd<int, 16> key = iota + (a0 + 16 * b);
                    unroll<16>([&](auto h) XE_AI {
                        s.template select<16, 1>(256 * b + 16 * h).merge(simd<float, 16>(ninf), key > (decltype(h)::value < 8 ? own : all - 1));
                    });
                });
            simd<float, 256> x = s.template select<256, 1>(0);
            unroll<NB - 1>([&](auto b) XE_AI { x = es::max<float>(x, simd<float, 256>(s.template select<256, 1>(256 * (b + 1)))); });
            const simd<float, 16> mn = es::max<float>(m, across<true, 16>(x));
            const es::simd_mask<16> up = mn > m;
            if (up.any()) {
                simd<float, 16> keep = 1.0f;
                keep.merge(es::exp(simd<float, 16>(m - mn)), up);
                l *= keep, l1 *= keep;
                unroll<16>([&](auto h) XE_AI {
                    const float f = keep[h];
                    unroll<W / 16>([&](auto d) XE_AI { o.template select<16, 1>(256 * d + 16 * h) *= f; });
                });
                m = mn;
            }
            simd<float, 256> e0 = 0.0f;
            unroll<NB>([&](auto b) XE_AI {
                simd<half, 256> w, wl;   // a head's 16 weights, and their rests
                unroll<16>([&](auto h) XE_AI {
                    simd<float, 16> e = es::exp(simd<float, 16>(s.template select<16, 1>(256 * b + 16 * h) - float(m[h])));
                    e0.template select<16, 1>(16 * h) += e;
                    e *= WS;
                    simd<half, 16> eh = e;
                    w.template select<16, 1>(16 * h) = eh;
                    eh = simd<float, 16>(e - simd<float, 16>(eh));
                    wl.template select<16, 1>(16 * h) = eh;
                });
                unroll<W / 32>([&](auto y) XE_AI {
                    // two blocks of 16 values by 16 keys, two keys' side by side
                    simd<half, 512> r = es::load_2d<half, 16, 16, 2, false, true>(vc, sw, sh, sw, x0 + 32 * y, a0 + 16 * b, hints);
                    unroll<2>([&](auto z) XE_AI {
                        const int d = 2 * y + z;
                        simd<half, 256> v2 = r.template select<256, 1>(256 * z);
                        unroll<2>([&](auto g8) XE_AI {
                            simd<float, 128> x = o.template select<128, 1>(256 * d + 128 * g8);
                            x = xm::dpas<8, 8, float>(x, v2, simd<half, 128>(w.template select<128, 1>(128 * g8)));
                            o.template select<128, 1>(256 * d + 128 * g8) = xm::dpas<8, 8, float>(x, v2, simd<half, 128>(wl.template select<128, 1>(128 * g8)));
                        });
                    });
                });
            });
            l1 += across<false, 16>(e0);
            if ((a0 / NK) % LN == LN - 1) l += l1, l1 = 0.0f;
        }
        l += l1;
        const simd<float, 16> inv = (1.0f / WS) / l;   // at least one key: the token's own
        unroll<H>([&](auto h) XE_AI {
            simd<float, W> v;
            unroll<W / 16>([&](auto d) XE_AI { v.template select<16, 1>(16 * d) = o.template select<16, 1>(256 * d + 16 * h); });
            v *= float(inv[h]);
            if (pair || decltype(h)::value < 8) es::block_store<float, W>(out + row_at(h), v, es::properties{es::alignment<8>});
        });
    }
};
}  // namespace

bool all_batch(sycl::queue& q, const float* qv, const uint16_t* kc, const uint16_t* vc, long long pos, int rows, int n_head, int kv_heads,
               int dim, float scale, float* out) {
    static const bool on = [] {   // STRATA_SYCL_ALL_XMX=0: a batch's attention over all keys by attend_batch_mkl()
        const char* v = std::getenv("STRATA_SYCL_ALL_XMX");
        return !(v && v[0] == '0');
    }();
    if (!on || dim != 256 || kv_heads < 1 || n_head != 8 * kv_heads || rows < 1 || pos < 0 || pos + rows > (1ll << 30) || !aligned(qv, 8) ||
        !aligned(kc, 64) || !aligned(vc, 64) || !aligned(out, 8) || pos + rows > (1 << 24) ||
        poly::xe::detect_intel_gen(q.get_device()) != poly::xe_caps::IntelGpuGen::Battlemage)
        return false;
    using K = AllKernel<32>;
    const K k{qv, reinterpret_cast<const half*>(kc), reinterpret_cast<const half*>(vc), out, int(pos), rows, kv_heads, scale};
    q.parallel_for(sycl::nd_range<1>(size_t(rows + 1) / 2 * kv_heads * K::WG, K::WG),
                   sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                   [k](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    return true;
}

// ---- NemoChonk's scores of the keys its attention may choose (nemochonk_kernels.cpp's idx_score4()), on the XMX engines
//
// A thread takes four tokens, their 16 queries a lane each, and KT keys, 16 at a time.  The threads of all the tokens over
// the same keys run next to each other, so the keys come from memory once a call and from the caches after that.  Queries as
// two halves each, as in BatchKernel.  One token alone stays with idx_score4(): no faster here, and writing lost 1 %.
namespace {
struct ScoreKernel {
    const float *q, *w;
    const half* keys;
    float* score;
    int stride, rows, pos;
    float wscale;
    static constexpr int D = 128, KT = 256, T = 4;
    static constexpr es::properties hints{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        namespace xm = es::xmx;
        const int blocks = (rows + T - 1) / T, id = int(it.get_global_id(0)), t0 = id % blocks * T, k0 = id / blocks * KT;
        const int last = pos + (t0 + T < rows ? t0 + T : rows) - 1;   // the block's last token's own key
        if (k0 > last) return;
        simd<int, 16 * D / 2> qb = 0, ql = 0;   // for each 16 of the values: 8 pairs by 16 lanes
        simd<float, 16> wt = 0.0f;
        unroll<T>([&](auto t) XE_AI {
            if (t0 + t >= rows) return;
            wt.template select<4, 1>(4 * t) = simd<float, 4>(es::block_load<float, 4>(w + (t0 + t) * 4, es::properties{es::alignment<4>})) * wscale;
            unroll<4>([&](auto h) XE_AI {
                constexpr int lane = 4 * decltype(t)::value + decltype(h)::value;
                simd<float, D> x = es::block_load<float, D>(q + (size_t(t0 + t) * 4 + h) * D, es::properties{es::alignment<4>});
                simd<half, D> a = x;
                qb.template select<D / 2, 16>(lane) = a.template bit_cast_view<int>();
                a = simd<float, D>(x - simd<float, D>(a));
                ql.template select<D / 2, 16>(lane) = a.template bit_cast_view<int>();
            });
        });
        const simd<int, 16> iota(0, 1);
        const unsigned sw = D * 2 - 1, sh = unsigned(last);   // rows past the last key: zeros
        for (int k = k0; k < k0 + KT && k <= last; k += 16) {
            simd<float, 256> s = 0.0f;   // a key's 16 lanes
            unroll<D / 32>([&](auto e) XE_AI {
                simd<half, 512> r = es::load_2d<half, 16, 16, 2>(keys, sw, sh, sw, 32 * e, k, hints);
                unroll<2>([&](auto z) XE_AI {
                    constexpr int d = 2 * decltype(e)::value + decltype(z)::value;
                    simd<half, 256> b = qb.template bit_cast_view<half>().template select<256, 1>(256 * d);
                    simd<half, 256> bl = ql.template bit_cast_view<half>().template select<256, 1>(256 * d);
                    unroll<2>([&](auto u) XE_AI {
                        simd<half, 128> ka = r.template select<128, 1>(256 * z + 128 * u);
                        simd<float, 128> x = s.template select<128, 1>(128 * u);
                        x = xm::dpas<8, 8, float>(x, b, ka);
                        s.template select<128, 1>(128 * u) = xm::dpas<8, 8, float>(x, bl, ka);
                    });
                });
            });
            s = es::max<float>(s, simd<float, 256>(0.0f));
            unroll<16>([&](auto y) XE_AI { s.template select<16, 1>(16 * y) *= wt; });
            simd<float, 128> a = s.template select<128, 2>(0) + s.template select<128, 2>(1);
            simd<float, 64> f = a.template select<64, 2>(0) + a.template select<64, 2>(1);   // a key's four tokens
            unroll<T>([&](auto t) XE_AI {
                if (t0 + t >= rows) return;
                const simd<float, 16> v = f.template select<16, 4>(t);
                float* to = score + size_t(t0 + t) * stride + k;
                const int own = pos + t0 + t;
                if (k + 15 <= own) es::block_store<float, 16>(to, v, es::properties{es::alignment<4>});
                else es::scatter<float, 16>(to, simd<uint32_t, 16>(iota * 4), v, es::simd_mask<16>(iota + k <= own));
            });
        }
    }
};
}  // namespace

bool idx_score(sycl::queue& q, const float* qx, const float* w, const uint16_t* keys, float* score, int score_stride, int rows,
               long long pos, float wscale) {
    static const bool on = [] {   // STRATA_SYCL_IDX_XMX=0: the scores a key a lane
        const char* v = std::getenv("STRATA_SYCL_IDX_XMX");
        return !(v && v[0] == '0');
    }();
    if (!on || rows < 2 || pos < 0 || pos + rows > (1 << 24) || !aligned(keys, 64) || !aligned(qx, 4) || !aligned(w, 4) || !aligned(score, 4) ||
        poly::xe::detect_intel_gen(q.get_device()) != poly::xe_caps::IntelGpuGen::Battlemage)
        return false;
    using K = ScoreKernel;
    const size_t units = size_t((rows + K::T - 1) / K::T) * size_t((pos + rows + K::KT - 1) / K::KT);
    q.parallel_for(sycl::nd_range<1>(units, 1), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                   [k = K{qx, w, reinterpret_cast<const half*>(keys), score, score_stride, rows, int(pos), wscale}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    return true;
}

// ---- the n_top keys with the best scores, in the order of their positions (nemochonk_kernels.cpp's idx_topk())
//
// A work-group of 64 threads a token, each with a piece of its scores and 128 of them a load, so many loads are in flight
// (as CUDA's idx_select_kernel reads 16 a thread before it uses any).  The n_top-th highest score comes 12, 12 and 8 bits at
// a time from a count in local memory; a level whose bin is taken whole ends it early.
namespace {
struct TopKernel {
    const float* score;
    int32_t* sel;
    int stride, sel_stride, n_top, pos;
    static constexpr int WG = 64, BINS = 4096, SUMS = BINS * 4, SLM = SUMS + WG * 8;
    // f(first key, its 16 scores as integers of the same order, the lanes in use), for the keys lo .. hi - 1
    template <class F> XE_AI static void scan(const float* s, int lo, int hi, F&& f) {
        const auto order = [](simd<float, 16> x) XE_AI {   // -0 as +0
            x += 0.0f;
            simd<uint32_t, 16> b = x.template bit_cast_view<uint32_t>(), r = b | 0x80000000u;
            r.merge(~b, b >= 0x80000000u);
            return r;
        };
        int i = lo;
        for (; i + 128 <= hi; i += 128) {
            simd<float, 128> v = es::block_load<float, 128>(s + i, es::properties{es::alignment<4>});
            unroll<8>([&](auto u) XE_AI { f(i + 16 * u, order(v.template select<16, 1>(16 * u)), es::simd_mask<16>(1)); });
        }
        const simd<int, 16> iota(0, 1);
        for (; i < hi; i += 16) {
            const es::simd_mask<16> in = iota + i < hi;
            simd<int, 16> at = iota;
            at.merge(simd<int, 16>(0), !in);
            f(i, order(es::gather<float, 16>(s + i, simd<uint32_t, 16>(at * 4))), in);
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        es::slm_init<SLM>();
        const int t = int(it.get_group(0)), u = int(it.get_local_id(0)), n = pos + t + 1;   // the keys this token sees
        const float* s = score + size_t(t) * stride;
        int32_t* out = sel + size_t(t) * sel_stride;
        const simd<int, 16> iota(0, 1);
        if (n <= n_top) {
            for (int i = u * 16; i < n_top; i += WG * 16) {
                simd<int, 16> x = iota + i;
                const es::simd_mask<16> in = x < n_top;
                x.merge(simd<int, 16>(-1), x >= n);
                es::scatter<int, 16>(out + i, simd<uint32_t, 16>(iota * 4), x, in);
            }
            return;
        }
        const int per = ((n + WG - 1) / WG + 127) / 128 * 128, lo = u * per < n ? u * per : n, hi = lo + per < n ? lo + per : n;
        uint32_t cut = 0, mask = 0;
        int want = n_top;
        bool whole = false;
        for (int level = 0; level < 3 && !whole; ++level) {
            const int bits = level < 2 ? 12 : 8, shift = level == 0 ? 20 : level == 1 ? 8 : 0;
            es::slm_block_store<int, 64>(u * 256, simd<int, 64>(0), es::properties{es::alignment<16>});
            es::barrier();
            scan(s, lo, hi, [&](int, simd<uint32_t, 16> k, es::simd_mask<16> in) XE_AI {
                const es::simd_mask<16> mine = in & ((k & mask) == cut);
                es::slm_atomic_update<es::atomic_op::inc, uint32_t, 16>(simd<uint32_t, 16>(((k >> shift) & ((1u << bits) - 1)) * 4), mine);
            });
            es::barrier();
            // the bin of the want-th from the top: among the threads' sums of 64 bins, then in those 64
            simd<int, 64> bins = es::slm_block_load<int, 64>(u * 256, es::properties{es::alignment<16>});
            es::slm_block_store<int, 1>(SUMS + u * 4, simd<int, 1>(es::reduce<int>(bins, std::plus<>())));
            es::barrier();
            const auto find = [&](simd<int, 64> c) XE_AI {   // and `want` less those above it
                int at = 63;
                for (; at > 0 && int(c[at]) < want; --at) want -= int(c[at]);
                return at;
            };
            const int part = find(es::slm_block_load<int, 64>(SUMS, es::properties{es::alignment<16>}));
            simd<int, 64> c = es::slm_block_load<int, 64>(part * 256, es::properties{es::alignment<16>});
            const int at = find(c);
            cut |= uint32_t(part * 64 + at) << shift;
            mask |= ((1u << bits) - 1) << shift;
            whole = int(c[at]) == want && cut > 0;
            es::barrier();
        }
        if (whole) cut -= 1, want = 0;   // every key from the bin's first on
        // the keys above the cut, and the first `want` on it
        simd<int, 16> above = 0, on = 0;
        scan(s, lo, hi, [&](int, simd<uint32_t, 16> k, es::simd_mask<16> in) XE_AI {
            above.merge(above + 1, in & (k > cut));
            on.merge(on + 1, in & (k == cut));
        });
        simd<int, 2> mine;
        mine[0] = es::reduce<int>(above, std::plus<>()), mine[1] = es::reduce<int>(on, std::plus<>());
        es::slm_block_store<int, 2>(SUMS + u * 8, mine);
        es::barrier();
        simd<int, 128> all = es::slm_block_load<int, 128>(SUMS, es::properties{es::alignment<16>});
        const simd<int, 64> id(0, 1);
        simd<int, 64> a = all.template select<64, 2>(0), e = all.template select<64, 2>(1);
        a.merge(simd<int, 64>(0), id >= u), e.merge(simd<int, 64>(0), id >= u);
        const int e0 = es::reduce<int>(e, std::plus<>());
        int at = es::reduce<int>(a, std::plus<>()) + (e0 < want ? e0 : want), left = want - e0;
        scan(s, lo, hi, [&](int i, simd<uint32_t, 16> k, es::simd_mask<16> in) XE_AI {
            const uint32_t eq = es::pack_mask(es::simd_mask<16>(in & (k == cut)));
            for (uint32_t m = es::pack_mask(es::simd_mask<16>(in & (k >= cut))); m; m &= m - 1) {
                const int j = int(es::fbl(m));
                if (eq >> j & 1 && left-- <= 0) continue;
                es::block_store<int, 1>(out + at++, simd<int, 1>(i + j));
            }
        });
    }
};
}  // namespace

bool idx_topk(sycl::queue& q, const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top, long long pos, int rows) {
    static const bool on = [] {   // STRATA_SYCL_TOPK_ESIMD=0: the selection a score a lane
        const char* v = std::getenv("STRATA_SYCL_TOPK_ESIMD");
        return !(v && v[0] == '0');
    }();
    if (!on || rows < 1 || n_top < 1 || pos < 0 || pos + rows > (1 << 24) || !aligned(score, 4) || !aligned(sel, 4) ||
        poly::xe::detect_intel_gen(q.get_device()) != poly::xe_caps::IntelGpuGen::Battlemage)
        return false;
    using K = TopKernel;
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * K::WG, K::WG),
                   [k = K{score, sel, score_stride, sel_stride, n_top, int(pos)}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    return true;
}

namespace {
// NemoChonk's GDP recurrence over a prompt batch: a thread keeps COLS columns of a head's state in registers, so that a
// step's key is loaded once for them and not once a column.  A token's operands come in while the one before it is
// computed, and the gates, a few bytes a token that each waited for memory, 16 tokens at a time.
struct GdpArgs {
    const float *qn, *kn, *vv, *alpha, *beta, *dt, *ssm_a;
    float *s, *out;
    int rows, heads;
    float* snap;
    size_t snap_stride;
    unsigned snaps;
};
template <int V, int COLS, int AHEAD> struct GdpKernel {   // V columns a head
    static constexpr int D = 128, R = 3;
    GdpArgs a;
    static XE_AI simd<float, COLS> dots(simd<float, D * COLS>& c, simd<float, D>& k) {
        simd<float, 16 * COLS> p;
        unroll<COLS>([&](auto j) XE_AI { p.template select<16, 1>(16 * j) = c.template select<16, 1>(D * j) * k.template select<16, 1>(0); });
        unroll<D / 16 - 1>([&](auto i) XE_AI {
            unroll<COLS>([&](auto j) XE_AI {
                constexpr int at = 16 * (decltype(i)::value + 1);
                p.template select<16, 1>(16 * j) = fmadd<16>(c.template select<16, 1>(D * j + at), k.template select<16, 1>(at), p.template select<16, 1>(16 * j));
            });
        });
        return sums<COLS>(p);
    }
    struct Token {   // a token's operands
        simd<float, D * R> k;
        simd<float, D> q;
        simd<float, COLS * R> v;
    };
    struct Gates {   // of 16 tokens
        simd<float, 16> decay;
        simd<float, 16 * R> g;
    };
    XE_AI void gates(Gates& x, int t, int h, float dt, float ah) const {
        simd<uint32_t, 16> at = es::min<uint32_t>(simd<uint32_t, 16>(0, 1) + uint32_t(t), simd<uint32_t, 16>(a.rows - 1));
        simd<float, 16> al = es::gather<float, 16>(a.alpha + h, simd<uint32_t, 16>(at * uint32_t(a.heads * 4)));
        al += dt;
        simd<float, 16> sp = es::log(simd<float, 16>(es::exp(al) + 1.0f));   // softplus
        sp.merge(al, al > 20.0f);
        x.decay = es::exp(simd<float, 16>(sp * ah));
        unroll<R>([&](auto u) XE_AI {
            simd<float, 16> b = es::gather<float, 16>(a.beta + u * a.heads + h, simd<uint32_t, 16>(at * uint32_t(R * a.heads * 4)));
            x.g.template select<16, 1>(16 * u) = es::inv(simd<float, 16>(es::exp(simd<float, 16>(-b)) + 1.0f));
        });
    }
    struct At {   // where a token's operands lie: moved on by a token at a time, without a product of 64 bits a load
        const float *k, *q, *v;
    };
    XE_AI void next(At& p) const { p.k += a.heads * (D * R), p.q += a.heads * D, p.v += a.heads * (V * R); }
    XE_AI void load(Token& x, const At& p) const {
        const int kr = a.heads * D, vr = a.heads * V;
        const float *k = p.k, *v = p.v;
        unroll<R>([&](auto u) XE_AI {
            x.k.template select<D, 1>(D * u) = load_row<D>(k);
            x.v.template select<COLS, 1>(COLS * u) = es::block_load<float, COLS>(v, es::properties{es::alignment<4>});
            k += kr, v += vr;
        });
        x.q = load_row<D>(p.q);
    }
    XE_AI void ahead(const At& p) const {
        const int kr = a.heads * D, vr = a.heads * V;
        const float *k = p.k, *v = p.v;
        unroll<R>([&](auto u) XE_AI {
            fetch<64>(k), fetch<64>(k + 64), fetch<1>(v);
            k += kr, v += vr;
        });
        fetch<64>(p.q), fetch<64>(p.q + 64);
    }
    XE_AI void step(simd<float, D * COLS>& c, Token& x, Gates& gt, int t, size_t va, float* out, int& kept) const {
        const float decay = gt.decay[t & 15];
        simd<float, R> g = gt.g.template select<R, 16>(t & 15);
        c *= decay;
        unroll<R>([&](auto u) XE_AI {
            simd<float, D> k = x.k.template select<D, 1>(D * u);
            simd<float, COLS> d = (x.v.template select<COLS, 1>(COLS * u) - dots(c, k)) * float(g[u]);
            unroll<D / 32>([&](auto i) XE_AI {
                unroll<COLS>([&](auto j) XE_AI {
                    c.template select<32, 1>(D * j + 32 * i) += k.template select<32, 1>(32 * i) * d.template replicate_w<32, 1>(j);
                });
            });
        });
        simd<float, COLS> o = dots(c, x.q);
        es::block_store<float, COLS>(out, o, es::properties{es::alignment<4>});
        if (a.snap && t < 32 && (a.snaps >> t & 1u)) {
            float* m = a.snap + size_t(kept++) * a.snap_stride + va * D;
            unroll<COLS>([&](auto j) XE_AI { es::block_store<float, D>(m + D * j, simd<float, D>(c.template select<D, 1>(D * j)), es::properties{es::alignment<8>}); });
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        const int id = int(it.get_global_id(0)), h = id / (V / COLS), j0 = id % (V / COLS) * COLS;
        const size_t ka = size_t(h) * D, va = size_t(h) * V + j0;
        simd<float, D * COLS> c;
        unroll<COLS>([&](auto j) XE_AI { c.template select<D, 1>(D * j) = load_row<D>(a.s + (va + j) * D); });
        const float dt = es::block_load<float, 1>(a.dt + h)[0], ah = es::block_load<float, 1>(a.ssm_a + h)[0];
        int kept = 0;
        Token x, y;
        Gates gt;
        At p{a.kn + ka, a.qn + ka, a.vv + va}, f = p;   // the next token to load, to ask for
        float* out = a.out + va;
        next(f);
        for (int t = 1; t < AHEAD && t < a.rows; ++t) ahead(f), next(f);
        load(x, p), next(p);
        for (int t = 0; t < a.rows; t += 2) {   // token t + 1's operands come in while t's are used, and so on
            if (t + AHEAD < a.rows) ahead(f), next(f);
            if (t + AHEAD + 1 < a.rows) ahead(f), next(f);
            if (t % 16 == 0) gates(gt, t, h, dt, ah);
            const bool two = t + 1 < a.rows;
            if (two) load(y, p), next(p);
            step(c, x, gt, t, va, out, kept), out += a.heads * V;
            if (!two) break;
            if (t + 2 < a.rows) load(x, p), next(p);
            step(c, y, gt, t + 1, va, out, kept), out += a.heads * V;
        }
        unroll<COLS>([&](auto j) XE_AI { es::block_store<float, D>(a.s + (va + j) * D, simd<float, D>(c.template select<D, 1>(D * j)), es::properties{es::alignment<8>}); });
    }
};
}  // namespace

bool gdp_batch(sycl::queue& q, const float* qn, const float* kn, const float* vv, const float* alpha, const float* beta, const float* dt,
               const float* ssm_a, float* s, float* out, int rows, int heads, int dim, int v_dim, int r, float* snap, size_t snap_stride,
               unsigned snaps) {
    static const bool on = [] {   // STRATA_SYCL_GDP_ESIMD=0: a column a sub-group
        const char* v = std::getenv("STRATA_SYCL_GDP_ESIMD");
        return !(v && v[0] == '0');
    }();
    if (!on || rows < 1 || heads < 1 || dim != 128 || (v_dim != 64 && v_dim != 128) || r != 3 || !aligned(qn, 8) || !aligned(kn, 8) ||
        !aligned(s, 8) || (snap && (!aligned(snap, 8) || snap_stride % 2)) ||
        poly::xe::detect_intel_gen(q.get_device()) != poly::xe_caps::IntelGpuGen::Battlemage)
        return false;
    constexpr int COLS = 2;   // three threads an execution unit for 24 heads of 64 columns
    const GdpArgs a{qn, kn, vv, alpha, beta, dt, ssm_a, s, out, rows, heads, snap, snap_stride, snaps};
    const sycl::nd_range<1> n(size_t(heads) * v_dim / COLS, 4);
    const sycl::ext::oneapi::experimental::properties big{sycl::ext::intel::experimental::grf_size<256>};
    if (v_dim == 64) q.parallel_for(n, big, [k = GdpKernel<64, COLS, 2>{a}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    else q.parallel_for(n, big, [k = GdpKernel<128, COLS, 2>{a}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    return true;
}

namespace {
// A recurrent layer's convolution, its activation and the norms of the queries' and keys' heads over a prompt batch: a
// thread takes 128 channels, a head of them, and 16 tokens, whose three before them it reads from x (the first ones'
// from the state).  conv4_silu() wrote each value for l2_norm_rows() to read and write again.
struct ConvArgs {
    const float* x[3];   // of the queries, the keys and the values, rows of ch[i] channels
    int ch[3];
    float* state;        // three values a channel, all channels one after the other
    const float* w;      // four a channel
    float* out;          // the queries' rows, then the keys', then the values'
    int rows;
    float eps, scale[2];
};
struct ConvKernel {
    static constexpr int D = 128, CB = 16, AHEAD = 4;
    ConvArgs a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        const int id = int(it.get_global_id(0)), units = (a.ch[0] + a.ch[1] + a.ch[2]) / D, u = id % units, r0 = id / units * CB;
        const int r1 = r0 + CB < a.rows ? r0 + CB : a.rows, all = u * D;
        const int part = all < a.ch[0] ? 0 : all < a.ch[0] + a.ch[1] ? 1 : 2;
        const int before = part == 0 ? 0 : part == 1 ? a.ch[0] : a.ch[0] + a.ch[1], ch = a.ch[part];
        const float* x = a.x[part] + size_t(r0) * ch + (all - before);
        float* out = a.out + size_t(before) * a.rows + size_t(r0) * ch + (all - before);
        const int most = r1 - r0;
        for (int t = 0; t < AHEAD && t < most; ++t) fetch<64>(x + t * ch), fetch<64>(x + t * ch + 64);
        simd<float, D> w0, w1, w2, w3, h[3];
        unroll<4>([&](auto i) XE_AI {   // the weights and the state lie channel by channel
            constexpr int at = 32 * decltype(i)::value;
            simd<float, 128> v = es::block_load<float, 128>(a.w + (size_t(all) + at) * 4, es::properties{es::alignment<8>});
            w0.template select<32, 1>(at) = v.template select<32, 4>(0), w1.template select<32, 1>(at) = v.template select<32, 4>(1);
            w2.template select<32, 1>(at) = v.template select<32, 4>(2), w3.template select<32, 1>(at) = v.template select<32, 4>(3);
        });
        float* st = a.state + size_t(all) * 3;
        if (r0 == 0) {
            unroll<4>([&](auto i) XE_AI {
                constexpr int at = 32 * decltype(i)::value;
                simd<float, 96> v;
                v.template select<64, 1>(0) = es::block_load<float, 64>(st + 3 * at, es::properties{es::alignment<8>});
                v.template select<32, 1>(64) = es::block_load<float, 32>(st + 3 * at + 64, es::properties{es::alignment<8>});
                unroll<3>([&](auto j) XE_AI { h[j].template select<32, 1>(at) = v.template select<32, 3>(int(j)); });
            });
        } else {
            unroll<3>([&](auto j) XE_AI { h[j] = load_row<D>(x - (3 - int(j)) * ch); });
        }
        const float scale = part < 2 ? a.scale[part] : 1.0f;
        for (int t = 0; t < most; ++t) {
            if (t + AHEAD < most) fetch<64>(x + AHEAD * ch), fetch<64>(x + AHEAD * ch + 64);
            simd<float, D> v = load_row<D>(x), y;
            simd<float, 16> ss = 0.0f;
            unroll<4>([&](auto i) XE_AI {
                constexpr int at = 32 * decltype(i)::value;
                simd<float, 32> s = h[0].template select<32, 1>(at) * w0.template select<32, 1>(at);
                s += h[1].template select<32, 1>(at) * w1.template select<32, 1>(at);
                s += h[2].template select<32, 1>(at) * w2.template select<32, 1>(at);
                s += v.template select<32, 1>(at) * w3.template select<32, 1>(at);
                s *= es::inv(simd<float, 32>(es::exp(simd<float, 32>(-s)) + 1.0f));
                y.template select<32, 1>(at) = s;
                ss += s.template select<16, 1>(0) * s.template select<16, 1>(0);
                ss += s.template select<16, 1>(16) * s.template select<16, 1>(16);
            });
            if (part < 2) y *= scale * float(es::rsqrt(simd<float, 1>(sum16(ss) + a.eps))[0]);
            es::block_store<float, D>(out, y, es::properties{es::alignment<8>});
            h[0] = h[1], h[1] = h[2], h[2] = v;
            x += ch, out += ch;
        }
        if (r0 == 0) {   // the only reader of the state leaves the next batch's, the last three rows of x
            x = a.x[part] + size_t(a.rows - 3) * ch + (all - before);
            unroll<3>([&](auto j) XE_AI { h[j] = load_row<D>(x + int(j) * ch); });
            unroll<4>([&](auto i) XE_AI {
                constexpr int at = 32 * decltype(i)::value;
                simd<float, 96> v;
                unroll<3>([&](auto j) XE_AI { v.template select<32, 3>(int(j)) = h[j].template select<32, 1>(at); });
                es::block_store<float, 64>(st + 3 * at, simd<float, 64>(v.template select<64, 1>(0)), es::properties{es::alignment<8>});
                es::block_store<float, 32>(st + 3 * at + 64, simd<float, 32>(v.template select<32, 1>(64)), es::properties{es::alignment<8>});
            });
        }
    }
};
}  // namespace

bool conv_norm_batch(sycl::queue& q, const float* qx, const float* kx, const float* vx, float* state, const float* w, float* out, int q_ch,
                     int k_ch, int v_ch, int rows, float eps, float q_scale, float k_scale) {
    if (rows < 2 * ConvKernel::CB || q_ch < 1 || k_ch < 1 || v_ch < 1 || q_ch % 128 || k_ch % 128 || v_ch % 128 || !aligned(qx, 8) ||
        !aligned(kx, 8) || !aligned(vx, 8) || !aligned(state, 8) || !aligned(w, 8) || !aligned(out, 8) ||
        poly::xe::detect_intel_gen(q.get_device()) != poly::xe_caps::IntelGpuGen::Battlemage)
        return false;
    const ConvArgs a{{qx, kx, vx}, {q_ch, k_ch, v_ch}, state, w, out, rows, eps, {q_scale, k_scale}};
    const size_t n = size_t((rows + ConvKernel::CB - 1) / ConvKernel::CB) * size_t((q_ch + k_ch + v_ch) / 128);
    q.parallel_for(sycl::nd_range<1>(n, 1), [k = ConvKernel{a}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    return true;
}

}  // namespace strata::poly::xe2
