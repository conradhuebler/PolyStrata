// engine/sycl/src/poly/mmvq_xe2.cpp - a decoded token's Q8_0 and MXFP4 products on Battlemage, in ESIMD.
//
// mmvq.cpp's kernels gather a few bytes a lane, and reach 330 to 420 GB/s on an Arc Pro B70; loads of 512 bytes reach
// 560 to 590.  Here a hardware thread holds the input in registers and reads its weight rows with such loads, in the
// file's own layout: a Q8_0 row of 3072 values (96 blocks of 34 bytes), an MXFP4 row of 4096 (128 of 17 bytes) and
// eight MXFP4 rows of 768 are whole cache lines.  The blocks are taken apart by register moves.
// The sums are mmvq.cpp's: element l % 16 of acc[l / 16] is lane l of its sub-group of 32, the blocks come in the same
// order and warp_sum()'s tree follows, so the bits are the same.  Built with -fp-model=precise: else the compiler
// reorders the additions of the unrolled loops (poly_tests/nemochonk_test.cpp).
#include "mmvq_xe2.hpp"

#include "xe.hpp"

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
template <int N, int AT = 0, int M> XE_AI inline void load_dwords(const int* p, simd<int, M>& to) {
    if constexpr (AT < N) {
        constexpr int left = N - AT, n = left >= 128 ? 128 : left >= 64 ? 64 : left >= 32 ? 32 : left >= 16 ? 16 : left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
        // loads of more than 64 dwords need an address that is a multiple of 8
        constexpr int k = n == 128 ? 8 : 4;
        to.template select<n, 1>(AT) = es::block_load<int, n>(p + AT, es::properties{es::alignment<k>});
        load_dwords<N, AT + n>(p, to);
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

// ---- Q8_0, 3072 inputs
constexpr int kMany = 8, QROWS = 4;
struct Q8Args {
    const uint8_t* w[kMany];
    const uint8_t* x[kMany];
    float* y[kMany];
    int t0[kMany + 1];   // the matrices' first threads
    int count;
};
struct Q8Kernel {
    static constexpr int NB = 96, NCH = NB / 4, ROW = NB * 34, PIECE = 32 * 34;   // a piece: 32 blocks, 17 registers
    Q8Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_FUNCTION {
        const int t = int(it.get_global_id(0));
        if (t >= a.t0[a.count]) return;
        int m = 0;
        while (t >= a.t0[m + 1]) ++m;
        const int r0 = (t - a.t0[m]) * QROWS;
        const int* xp = reinterpret_cast<const int*>(a.x[m]);
        simd<int, 32> x[NCH];     // four blocks' values
        simd<float, NB> xd;
        unroll<3>([&](auto p) XE_AI {
            simd<int, 32 * 9> raw;
            load_dwords<32 * 9>(xp + 32 * 9 * p, raw);
            unroll<32>([&](auto b) XE_AI {
                constexpr int at = 32 * decltype(p)::value + decltype(b)::value;
                x[at / 4].template select<8, 1>(8 * (at % 4)) = raw.template select<8, 1>(9 * b + 1);
            });
            simd<sycl::half, 32> h = raw.template bit_cast_view<sycl::half>().template select<32, 18>(0);
            xd.template select<32, 1>(32 * p) = h;
        });
        simd<float, QROWS> out;
        for (int r = 0; r < QROWS; ++r) {
            const uint8_t* wr = a.w[m] + size_t(r0 + r) * ROW;
            simd<float, 16> a0 = 0.0f, a1 = 0.0f;
            unroll<3>([&](auto p) XE_AI {
                simd<int, PIECE / 4> raw;
                load_dwords<PIECE / 4>(reinterpret_cast<const int*>(wr + PIECE * p), raw);
                auto rw = raw.template bit_cast_view<short>();
                simd<sycl::half, 32> wh = raw.template bit_cast_view<sycl::half>().template select<32, 17>(0);
                simd<float, 32> wd = wh;
                unroll<8>([&](auto c) XE_AI {
                    constexpr int k = 8 * decltype(p)::value + decltype(c)::value;
                    simd<short, 64> q;
                    unroll<4>([&](auto b) XE_AI {
                        q.template select<16, 1>(16 * b) = rw.template select<16, 1>(17 * (4 * c + b) + 1);
                    });
                    simd<int, 32> qi = q.template bit_cast_view<int>();
                    simd<int, 32> s = es::dp4a<int>(simd<int, 32>(0), qi, x[k]);
                    simd<float, 16> f = simd<int, 16>(s.template select<16, 2>(0) + s.template select<16, 2>(1));
                    simd<float, 16> v = by4(xd.template select<4, 1>(4 * k)) * f;
                    if constexpr (k % 2 == 0) a0 = fmadd(by4(wd.template select<4, 1>(4 * c)), v, a0);
                    else a1 = fmadd(by4(wd.template select<4, 1>(4 * c)), v, a1);
                });
            });
            out[r] = tree_sum(a0, a1);
        }
        es::block_store<float, QROWS>(a.y[m] + r0, out);
    }
};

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

// ---- MXFP4, a prompt batch's rows: 16 matrix rows a thread against 8 input rows an instruction (dpas)
XE_AI inline simd<uint32_t, 64> fp4_bytes64(simd<uint32_t, 64> q) {   // fp4_bytes() of four registers
    simd<uint32_t, 64> m = q & 0x07070707u, b2 = (m >> 2) & 0x01010101u;
    simd<uint32_t, 64> v = m + (m & (b2 * 3u)) + ((m & (m >> 1) & b2) << 1), sg = ((q >> 3) & 0x01010101u) * 0xFFu;
    simd<uint32_t, 64> neg = (simd<uint32_t, 64>(0x80808080u) - v) ^ 0x80808080u;
    return (v & ~sg) | (neg & sg);
}
constexpr int kPromptChunks = 3;   // of 8 input rows, that a thread takes with one pass over its matrix rows
struct GroupedArgs {
    const uint8_t* w;
    const int64_t* at;
    const int32_t* bounds;
    const int8_t* codes;   // rows x K
    const float* scales;   // rows x K / 32
    float* y;
    int64_t ldy;
    int rows, groups, passes;
};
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
    template <int TC> XE_AI void take(int m, int r0, int lo, int hi) const {
        const uintptr_t p = reinterpret_cast<uintptr_t>(a.w + a.at[m]) + size_t(r0) * ROW;
        simd<float, 128> acc[TC];
        unroll<TC>([&](auto c) XE_AI { acc[c] = 0.0f; });
        for (int u = 0; u < NB / 8; ++u) {
            simd<uint32_t, 34 * 16> col;
            columns(p + size_t(u) * 136, col);
            simd<float, 64> sx[TC];
            unroll<TC>([&](auto c) XE_AI {
                sx[c] = es::load_2d<float, 8, 8, 1, true, false>(a.scales, NB * 4 - 1, a.rows - 1, NB * 4 - 1, 8 * u, lo + 8 * c);
            });
            unroll<4>([&](auto h) XE_AI {   // two blocks of the inputs a load
                simd<int8_t, 512> x[TC];
                unroll<TC>([&](auto c) XE_AI {
                    x[c] = es::load_2d<int8_t, 32, 8, 2, false, false>(a.codes, K - 1, a.rows - 1, K - 1, 256 * u + 64 * h, lo + 8 * c);
                });
                unroll<2>([&](auto g) XE_AI {
                    constexpr int b = 2 * decltype(h)::value + decltype(g)::value, first = (17 * b + 1) / 4, sh = (17 * b + 1) % 4 * 8;
                    simd<uint32_t, 64> q;
                    if constexpr (sh == 0) q = col.template select<64, 1>(16 * first);
                    else q = (col.template select<64, 1>(16 * first) >> sh) | (col.template select<64, 1>(16 * (first + 1)) << (32 - sh));
                    simd<uint32_t, 16> e = (col.template select<16, 1>(16 * (17 * b / 4)) >> (17 * b % 4 * 8)) & 0xFFu;
                    simd<uint32_t, 16> bits = (e - 1u) << 23;
                    simd<uint32_t, 16> tiny = simd<uint32_t, 16>(0x00200000u) << e;
                    bits.merge(tiny, e < 2u);
                    simd<float, 16> wd1 = bits.template bit_cast_view<float>();
                    simd<float, 128> wd = wd1.template replicate<8>();
                    simd<uint32_t, 128> v;
                    v.template select<64, 1>(0) = fp4_bytes64(q & 0x0F0F0F0Fu);
                    v.template select<64, 1>(64) = fp4_bytes64((q >> 4) & 0x0F0F0F0Fu);
                    simd<int8_t, 512> vb = v.template bit_cast_view<int8_t>();
                    unroll<TC>([&](auto c) XE_AI {
                        simd<int8_t, 256> xb = x[c].template select<256, 1>(256 * g);
                        simd<int, 128> s = es::xmx::dpas<8, 8, int, int, int8_t, int8_t>(simd<int, 128>(0), vb, xb);
                        simd<float, 128> f = s;
                        simd<float, 128> d = sx[c].template replicate_vs_w_hs<8, 1, 16, 0>(8 * b);
                        acc[c] = sycl::ext::intel::experimental::esimd::fma(wd, simd<float, 128>(d * f), acc[c]);
                    });
                });
            });
        }
        unroll<TC>([&](auto c) XE_AI {
            unroll<8>([&](auto t) XE_AI {
                const int r = lo + 8 * c + t;
                if (r < hi) es::block_store<float, 16>(a.y + size_t(r) * a.ldy + r0, simd<float, 16>(acc[c].template select<16, 1>(16 * t)), es::properties{es::alignment<4>});
            });
        });
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_FUNCTION {
        const int m = int(it.get_group(0)), t = int(it.get_global_id(1));
        if (t >= a.groups * a.passes) return;
        const int lo = a.bounds[m] + t / a.groups * 8 * kPromptChunks, hi = a.bounds[m + 1], left = hi - lo;
        if (left <= 0) return;
        const int r0 = t % a.groups * 16;
        if (left > 16) take<3>(m, r0, lo, hi);
        else if (left > 8) take<2>(m, r0, lo, hi);
        else take<1>(m, r0, lo, hi);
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

bool q8_many(sycl::queue& q, const void* const* w, const void* const* x, float* const* y, const int* n_out, int count,
             int n_in) {
    if (n_in != 3072 || count < 1 || count > kMany || !card_ok(q)) return false;
    Q8Args a{};
    a.count = count;
    for (int i = 0; i < count; ++i) {
        if (n_out[i] < 1 || n_out[i] % QROWS || !aligned(w[i], 8) || !aligned(x[i], 8) || !aligned(y[i], 4)) return false;
        a.w[i] = static_cast<const uint8_t*>(w[i]);
        a.x[i] = static_cast<const uint8_t*>(x[i]);
        a.y[i] = y[i];
        a.t0[i + 1] = a.t0[i] + n_out[i] / QROWS;
    }
    const size_t n = size_t(a.t0[count] + WG - 1) / WG * WG;
    q.parallel_for(sycl::nd_range<1>(n, WG), [k = Q8Kernel{a}](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { k(it); });
    return true;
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
                   const int32_t* bounds, int64_t total_rows, int max_rows, float* Y, int64_t ldy) {
    if (n_mats < 1 || max_rows < 1) return;
    const uint8_t* x = static_cast<const uint8_t*>(xq);
    const int per = 8 * kPromptChunks;
    const GroupedArgs a{static_cast<const uint8_t*>(W), at, bounds, reinterpret_cast<const int8_t*>(x),
                        reinterpret_cast<const float*>(x + prompt_scales_at(total_rows, K)), Y, ldy, int(total_rows),
                        n_out / 16, (max_rows + per - 1) / per};
    const sycl::nd_range<2> r({size_t(n_mats), size_t(a.groups * a.passes + WG - 1) / WG * WG}, {1, WG});
    if (K == 768) q.parallel_for(r, [k = GroupedKernel<24>{a}](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { k(it); });
    else q.parallel_for(r, [k = GroupedKernel<128>{a}](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { k(it); });
}

}  // namespace strata::kernels::xe2
