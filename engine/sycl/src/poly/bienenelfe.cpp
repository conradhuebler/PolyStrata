// engine/sycl/src/poly/bienenelfe.cpp - Bienenelfe 1.1's sparse attention on SYCL (include/strata/poly/kernels.hpp).
//
// The reference is llama.cpp's graph of the model (src/models/bienenelfe1.cpp: ggml_round_nvfp4,
// ggml_lightning_indexer, ggml_top_k, ggml_top_k_mask) and transformers' Bienenelfe1_1Indexer.  A query's routing
// score of a key is sum_h relu(q[h] . k) * w over the routing heads, w = 1 / (n_route * sqrt(dim)), q and k rounded
// to NVFP4.  Among equal scores the earlier key is taken, as transformers does (llama.cpp's partial_sort leaves it
// open).  Compiled with -fp-model=precise: the rounding's divisions are divisions.
#include "attend_xe2.hpp"
#include "dev.hpp"

#include "strata/poly/kernels.hpp"

#include <oneapi/mkl/blas.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

// The reference rounds two quotients, max|x| / 6 and x / scale, and a tie of the second (a quotient that is a value
// halfway between two codes) is decided by the float the division gives.  The card's division is not that float in
// every case (a block's mean of 0.1025390625 over a scale of 0.05859375 came out below 1.75), so the quotients are
// made here from the bits: fl(x / d) for a float x of 2^-100 or more and a divisor d of 1 to 15, rounded to nearest
// even, as the host's division gives it.
inline float div_small(float x, uint32_t d) {
    const uint32_t bx = sycl::bit_cast<uint32_t>(x);
    const uint32_t n = ((bx & 0x7fffffu) | 0x800000u) << 5;   // x = n * 2^(e - 155)
    const uint32_t quot = n / d, rem = n % d;                  // 2^24 < quot < 2^29
    const int sh = 31 - (int) sycl::clz(quot) - 23;            // 1 to 5: quot >> sh has 24 bits
    uint32_t mant = quot >> sh;
    const uint32_t low = quot & ((1u << sh) - 1u), half = 1u << (sh - 1);
    mant += (low > half || (low == half && (rem != 0u || (mant & 1u)))) ? 1u : 0u;
    return sycl::bit_cast<float>((((bx >> 23) + uint32_t(sh) - 5u) << 23) + (mant - 0x800000u));   // a carry goes into the exponent
}
// ggml_fp32_to_f8_e4m3() and back for a scale in [2^-9, inf): below 2^-6 a multiple of 2^-9, else three bits of
// mantissa, both rounded to even, and 448 at most
inline float e4m3(float x) {
    if (x < 0.015625f) {
        const float v = x * 512.0f;   // 1 to 8
        const int whole = (int) v;
        const float part = v - float(whole);
        return float(part > 0.5f || (part == 0.5f && (whole & 1)) ? whole + 1 : whole) * (1.0f / 512.0f);
    }
    if (x >= 448.0f) return 448.0f;
    uint32_t u = sycl::bit_cast<uint32_t>(x);
    const uint32_t rem = u & 0xfffffu;
    u >>= 20;
    if (rem > 0x80000u || (rem == 0x80000u && (u & 1u))) ++u;
    const float r = sycl::bit_cast<float>(u << 20);
    return r > 448.0f ? 448.0f : r;
}
// ggml's round_e2m1(): the nearest of 0, 0.5, 1, 1.5, 2, 3, 4, 6 to |x|, ties to the even code
inline float e2m1(float ax) {
    return ax <= 0.25f ? 0.0f : ax < 0.75f ? 0.5f : ax <= 1.25f ? 1.0f : ax < 1.75f ? 1.5f :
           ax <= 2.5f ? 2.0f : ax < 3.5f ? 3.0f : ax <= 5.0f ? 4.0f : 6.0f;
}
// 16 values in place
inline void round16(float* v) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
    // max|x| / 6 below 2^-9 is 2^-9 (a max below 2^-11 is far below it)
    const float sixth = amax >= 0.00048828125f ? div_small(amax, 6u) : 0.0f;
    const float scale = e4m3(sycl::fmax(sixth, 0.001953125f));
    // the scale has four bits: d * 2^(es - 130), d from 8 to 15
    const uint32_t bs = sycl::bit_cast<uint32_t>(scale);
    const uint32_t d = ((bs & 0x7fffffu) | 0x800000u) >> 20, es = bs >> 23;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float ax = sycl::fabs(v[j]);
        float code = 0.0f;   // |x| / scale below 1 / 8 is the code 0
        if (ax >= scale * 0.125f) {
            const uint32_t bq = sycl::bit_cast<uint32_t>(div_small(ax, d)) + ((130u - es) << 23);   // times 2^(130 - es)
            code = e2m1(sycl::bit_cast<float>(bq));
        }
        v[j] = sycl::copysign(code * scale, v[j]);
    }
}

// a score as a key that orders it: 0 for a key that is not a candidate (a negative score), else its bits and one
inline uint32_t okey(float s) { return s >= 0.0f ? sycl::bit_cast<uint32_t>(s) + 1u : 0u; }

constexpr int kBieMklRows = 16;   // from so many tokens a call's routing products go to oneMKL
constexpr int kSelLanes = 256;   // a token's work-group in the selections
constexpr int kAttLanes = 128;   // and in the attention: a lane a value of the head

// The `k` largest of the scores at s (candidates: score >= 0), the earlier among equals.  Every lane of the group
// calls it with its own keys [lo, hi), which follow the keys of the lanes before it; on return `thr` is the lowest key
// taken, `take` how many of the lane's keys at it the lane takes, `before` the keys the lanes before it take and
// `all` the keys taken.  The cut is found a byte of the key at a time, in bins of the group's local memory (`mem`:
// kPickInts ints) that every lane then reads for itself: a barrier a byte, where a reduction over the group for
// each bit of the key took most of a decoded token's selection (555 -> 226 us at 40,000 keys on an Arc B70).
constexpr int kPickInts = 5 * 256 + 2 * kSelLanes;
struct Picked {
    uint32_t thr;
    int take, before, all;
};
inline Picked pick_top(const sycl::nd_item<2>& it, const float* s, int lo, int hi, int k, int* mem) {
    using Count = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                   sycl::access::address_space::local_space>;
    const auto g = it.get_group();
    const int lane = (int) it.get_local_id(1);
    int* total_at = mem + 4 * 256;            // the candidates, past the four bytes' bins
    int* gts = mem + 5 * 256, *eqs = gts + kSelLanes;   // a lane's keys above the cut and at it
    for (int i = lane; i < 5 * 256; i += kSelLanes) mem[i] = 0;
    sycl::group_barrier(g);
    uint32_t cut = 0u, mask = 0u;
    int want = k, total = 0;
    for (int byte = 0; byte < 4; ++byte) {
        const int shift = 24 - 8 * byte;
        int* bins = mem + byte * 256;
        int c = 0;
        for (int j = lo; j < hi; ++j) {
            const uint32_t key = okey(s[j]);
            if (key == 0u) continue;
            ++c;
            if ((key & mask) == cut) Count(bins[(key >> shift) & 255u]) += 1;
        }
        if (byte == 0 && c) Count(total_at[0]) += c;
        sycl::group_barrier(g);
        if (byte == 0) total = total_at[0];
        if (total <= k) break;   // every candidate is taken: the same for every lane
        int bin = 255, above = 0;
        while (bin > 0 && above + bins[bin] < want) above += bins[bin], --bin;
        want -= above;
        cut |= uint32_t(bin) << shift;
        mask |= 255u << shift;
    }
    const bool cutting = total > k;
    const uint32_t thr = cutting ? cut : 1u;   // of the keys at the cut, the first `want`
    int gt = 0, eq = 0;
    for (int j = lo; j < hi; ++j) {
        const uint32_t key = okey(s[j]);
        gt += key > thr;
        eq += key == thr;
    }
    gts[lane] = gt, eqs[lane] = eq;
    sycl::group_barrier(g);
    int before = 0, eq_before = 0;
    for (int i = 0; i < lane; ++i) {
        const int e = eqs[i];
        before += gts[i] + (cutting ? std::max(0, std::min(e, want - eq_before)) : e);
        eq_before += e;
    }
    Picked p;
    p.thr = thr;
    p.take = cutting ? std::max(0, std::min(eq, want - eq_before)) : eq;
    p.before = before;
    p.all = cutting ? k : total;
    return p;
}

// sum_h relu(q[h] . k) * w for the n_route heads at q, k the dim floats at kf
template <int DIM> inline float route_score(const float* q, const float* kf, int n_route, float w) {
    float score = 0.0f;
    for (int h = 0; h < n_route; ++h) {
        const float* qh = q + size_t(h) * DIM;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int i = 0; i < DIM; i += 4) {
            d0 += qh[i] * kf[i];
            d1 += qh[i + 1] * kf[i + 1];
            d2 += qh[i + 2] * kf[i + 2];
            d3 += qh[i + 3] * kf[i + 3];
        }
        const float d = (d0 + d1) + (d2 + d3);
        score += sycl::fmax(d, 0.0f) * w;
    }
    return score;
}

void check(const BieShape& s) {
    if (s.dim != 128 || s.block != 16 || s.n_head % s.kv_heads || s.n_route > s.n_head / s.kv_heads || s.n_route <= 0 ||
        s.top_k <= 0 || s.sink < 0 || s.recent <= 0 || s.pool_blocks <= 0)
        throw std::invalid_argument("Bienenelfe 1.1's sparse attention on SYCL takes heads of 128 values and blocks of 16 keys");
}
// the keys a call's launches are sized for
inline long long keys_of(const BieRows& r) { return r.at ? (long long) r.room : (long long) r.pos + r.rows; }

}  // namespace

void nvfp4_round(const float* x, float* y, size_t n, void* stream) {
    if (n % 16) throw std::invalid_argument("nvfp4_round: whole blocks of 16 values");
    if (!n) return;
    q(stream).parallel_for(sycl::range<1>(n / 16), [=](sycl::id<1> id) {
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = x[id[0] * 16 + j];
        round16(v);
#pragma unroll
        for (int j = 0; j < 16; ++j) y[id[0] * 16 + j] = v[j];
    });
}

void bie_block_keys(const uint16_t* kcache, float* blk, const BieShape& s, const BieRows& r, void* stream) {
    check(s);
    const long long nb = keys_of(r) / s.block;
    if (r.rows <= 0 || nb <= 0) return;
    const int dim = s.dim, width = s.kv_heads * s.dim, block = s.block, rows = r.rows;
    const long long pos = (long long) r.pos;
    const long long* at = r.at;
    q(stream).parallel_for(sycl::range<2>(size_t(nb), size_t(dim / 16)), [=](sycl::id<2> id) {
        const long long last = (at ? at[0] : pos) + rows - 1;   // the call's last token: it sees the most blocks
        const int b = (int) id[0], g = (int) id[1];
        if (b >= (int) ((last + 1) / block)) return;
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = 0.0f;
        const uint16_t* k0 = kcache + size_t(b) * block * width + size_t(g) * 16;
        for (int m = 0; m < block; ++m) {   // in the keys' order, as the reference adds its slabs
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] += half_to_float(k0[size_t(m) * width + j]);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= 1.0f / float(block);
        round16(v);
        float* o = blk + size_t(b) * dim + size_t(g) * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = v[j];
    });
}

void bie_pool(const float* qr, const float* blk, uint32_t* pool, int pool_rows, int pool_words, int slot, float* score,
              const BieShape& s, const BieRows& r, void* stream) {
    check(s);
    const long long nb = keys_of(r) / s.block;
    if (r.rows <= 0 || nb <= s.pool_blocks) return;   // no token of the call sees more blocks than a pool holds
    if (nb > (long long) pool_words * 32) throw std::invalid_argument("bie_pool: the pool has no bit for a block");
    const int dim = s.dim, n_route = s.n_route, block = s.block, top = s.pool_blocks, rows = r.rows;
    const size_t q_stride = size_t(s.n_head) * s.dim;
    const float w = 1.0f / (float(n_route) * std::sqrt(float(dim)));
    const long long pos = (long long) r.pos;
    const long long* at = r.at;
    const int stride = (int) nb;
    q(stream).parallel_for(sycl::range<2>(size_t(rows), size_t(nb)), [=](sycl::id<2> id) {
        const int t = (int) id[0], b = (int) id[1];
        const long long p = (at ? at[0] : pos) + t;
        const int seen = (int) ((p + 1) / block);
        float sc = -1.0f;
        if (seen > top && b < seen) sc = route_score<128>(qr + size_t(t) * q_stride, blk + size_t(b) * dim, n_route, w);
        score[size_t(t) * stride + b] = sc;
    });
    q(stream).submit([&](sycl::handler& h) {
    sycl::local_accessor<int, 1> lmem(sycl::range<1>(kPickInts), h);
    h.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(rows), kSelLanes), sycl::range<2>(1, kSelLanes)),
                   [=](sycl::nd_item<2> it) {
        const int t = (int) it.get_global_id(0), lane = (int) it.get_local_id(1);
        const long long p = (at ? at[0] : pos) + t;
        const int seen = (int) ((p + 1) / block);
        if (seen <= top) return;   // the same for every lane of the token
        uint32_t* bits = pool + size_t(slot >= 0 ? slot + t : (int) (p % pool_rows)) * pool_words;
        const float* sc = score + size_t(t) * stride;
        // a lane's blocks are whole words of the pool
        const int per = ((seen + kSelLanes - 1) / kSelLanes + 31) / 32 * 32;
        const int lo = std::min(lane * per, seen), hi = std::min(lo + per, seen);
        for (int wd = lane; wd < pool_words; wd += kSelLanes) bits[wd] = 0u;
        sycl::group_barrier(it.get_group());
        const Picked pk = pick_top(it, sc, lo, hi, top, lmem.get_multi_ptr<sycl::access::decorated::no>().get());
        int take = pk.take;
        uint32_t word = 0u;
        for (int j = lo; j < hi; ++j) {
            const uint32_t key = okey(sc[j]);
            bool on = key > pk.thr;
            if (key == pk.thr && take > 0) on = true, --take;
            word |= on ? 1u << (j & 31) : 0u;
            if ((j & 31) == 31 || j == hi - 1) bits[j >> 5] = word, word = 0u;
        }
    });
    });
}

void bie_select(const float* qr, const uint16_t* kcache, const uint32_t* pool, int pool_rows, int pool_words, int slot,
                float* score, size_t score_floats, int32_t* sel, int sel_stride, const BieShape& s, const BieRows& r,
                void* stream) {
    check(s);
    if (r.rows <= 0) return;
    if (sel_stride < s.top_k + 1) throw std::invalid_argument("bie_select: a token's selection has top_k rows and their number");
    const long long keys = std::max<long long>(keys_of(r) - s.recent, 1);   // the last token's candidates end here
    if (pool && keys_of(r) / s.block > (long long) pool_words * 32) throw std::invalid_argument("bie_select: the pool has no bit for a block");
    const int dim = s.dim, width = s.kv_heads * s.dim, n_route = s.n_route, block = s.block, top_blocks = s.pool_blocks,
              rows = r.rows, sink = s.sink, recent = s.recent, top_k = s.top_k;
    const size_t q_stride = size_t(s.n_head) * s.dim;
    const float w = 1.0f / (float(n_route) * std::sqrt(float(dim)));
    const long long pos = (long long) r.pos;
    const long long* at = r.at;
    const size_t stride = size_t(keys);
    if (score_floats < size_t(rows) * stride) throw std::invalid_argument("bie_select: no room for the tokens' scores");
    // A prompt batch: the heads' products by oneMKL on the XMX engines, the rounded queries as halves (they are exact
    // as such) against the cache's own halves, a head's tokens side by side as in attend_batch().  The products lie
    // past the scores, then the queries: (n_route + 1) floats a token and key, and n_route * dim halves a token.
    static const bool mkl_on = [] {   // STRATA_BIE_MKL=0: the kernel's own products for a batch too
        const char* v = std::getenv("STRATA_BIE_MKL");
        return !(v && v[0] == '0');
    }();
    const size_t prod_at = size_t(rows) * stride, q_at = prod_at * (size_t(n_route) + 1);
    if (mkl_on && !at && rows >= kBieMklRows && q_at + (size_t(rows) * n_route * dim + 1) / 2 <= score_floats) {
        float* S = score + prod_at;
        auto* qh = reinterpret_cast<sycl::half*>(score + q_at);
        q(stream).parallel_for(sycl::range<1>(size_t(rows) * n_route * dim), [=](sycl::id<1> id) {
            const size_t i = id[0], h = i / (size_t(rows) * dim), t = (i / dim) % rows, j = i % dim;
            qh[i] = sycl::half(qr[t * q_stride + h * dim + j]);
        });
        try {
            sycl::queue& sq = q(stream).q;
            oneapi::mkl::blas::column_major::gemm(sq, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                                                  (int64_t) keys, int64_t(n_route) * rows, dim, 1.0f,
                                                  reinterpret_cast<const sycl::half*>(kcache), width, qh, dim, 0.0f, S,
                                                  (int64_t) keys);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("bie_select (oneMKL): ") + e.what());
        }
        q(stream).parallel_for(sycl::range<2>(size_t(rows), size_t(keys)), [=](sycl::id<2> id) {
            const int t = (int) id[0], j = (int) id[1];
            const long long p = pos + t;
            bool cand = j >= sink && j <= (int) p - recent;
            if (cand && pool && (int) ((p + 1) / block) > top_blocks) {
                const uint32_t* bits = pool + size_t(slot >= 0 ? slot + t : (int) (p % pool_rows)) * pool_words;
                cand = (bits[(j / block) >> 5] >> ((j / block) & 31)) & 1u;
            }
            float sc = -1.0f;
            if (cand) {
                sc = 0.0f;
                for (int h = 0; h < n_route; ++h) sc += sycl::fmax(S[(size_t(h) * rows + t) * stride + j], 0.0f) * w;
            }
            score[size_t(t) * stride + j] = sc;
        });
    } else {
        q(stream).parallel_for(sycl::range<2>(size_t(rows), size_t(keys)), [=](sycl::id<2> id) {
            const int t = (int) id[0], j = (int) id[1];
            const long long p = (at ? at[0] : pos) + t;
            bool cand = j >= sink && j <= (int) p - recent;
            if (cand && pool && (int) ((p + 1) / block) > top_blocks) {
                const uint32_t* bits = pool + size_t(slot >= 0 ? slot + t : (int) (p % pool_rows)) * pool_words;
                cand = (bits[(j / block) >> 5] >> ((j / block) & 31)) & 1u;
            }
            float sc = -1.0f;
            if (cand) {
                float kf[128];
                const uint16_t* kr = kcache + size_t(j) * width;
                for (int i = 0; i < 128; ++i) kf[i] = half_to_float(kr[i]);
                sc = route_score<128>(qr + size_t(t) * q_stride, kf, n_route, w);
            }
            score[size_t(t) * stride + j] = sc;
        });
    }
    q(stream).submit([&](sycl::handler& h) {
    sycl::local_accessor<int, 1> lmem(sycl::range<1>(kPickInts), h);
    h.parallel_for(sycl::nd_range<2>(sycl::range<2>(size_t(rows), kSelLanes), sycl::range<2>(1, kSelLanes)),
                   [=](sycl::nd_item<2> it) {
        const int t = (int) it.get_global_id(0), lane = (int) it.get_local_id(1);
        const long long p = (at ? at[0] : pos) + t;
        const int n = (int) std::max<long long>(p - recent + 1, 0);   // the keys below the recent ones
        const float* sc = score + size_t(t) * stride;
        const int per = (n + kSelLanes - 1) / kSelLanes;
        const int lo = std::min(lane * per, n), hi = std::min(lo + per, n);
        const Picked pk = pick_top(it, sc, lo, hi, top_k, lmem.get_multi_ptr<sycl::access::decorated::no>().get());
        int32_t* out = sel + size_t(t) * sel_stride;
        if (lane == 0) out[0] = pk.all;
        int at_ = 1 + pk.before, take = pk.take;
        for (int j = lo; j < hi; ++j) {
            const uint32_t key = okey(sc[j]);
            bool on = key > pk.thr;
            if (key == pk.thr && take > 0) on = true, --take;
            if (on) out[at_++] = j;
        }
    });
    });
}

void bie_attend(const float* q_, const uint16_t* kcache, const uint16_t* vcache, const int32_t* sel, int sel_stride,
                float* out, float scale, const BieShape& s, const BieRows& r, void* stream) {
    check(s);
    if (r.rows <= 0) return;
    if (!r.at && r.rows >= 32 &&
        xe2::bie_batch(q(stream).q, q_, kcache, vcache, sel, sel_stride, out, scale, s.dim, s.n_head, s.kv_heads, s.sink, s.recent,
                       (long long) r.pos, r.rows))
        return;
    using HV = sycl::vec<sycl::half, 4>;
    using FV = sycl::vec<float, 4>;
    const int dim = s.dim, n_head = s.n_head, per_kv = s.n_head / s.kv_heads, width = s.kv_heads * s.dim, sink = s.sink,
              recent = s.recent, rows = r.rows;
    // a token alone shares its keys out to 32 parts, each a sub-group; a few tokens to 8
    const int splits = rows == 1 ? 32 : rows <= 8 ? 8 : 1;
    const long long pos = (long long) r.pos;
    const long long* at = r.at;
    const auto* kc = reinterpret_cast<const sycl::half*>(kcache);
    const auto* vc = reinterpret_cast<const sycl::half*>(vcache);
    // A work-group a token and head, a sub-group a part of its keys, a lane four values of the head: one pass over
    // the keys with a running maximum (the weights and the weighted values are scaled down when it rises).
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lm(sycl::range<1>(size_t(splits) * 2), h);
        sycl::local_accessor<float, 1> lv(sycl::range<1>(splits > 1 ? size_t(splits) * dim : 1), h);
        h.parallel_for(grid(unsigned(rows * n_head), 1, 1, unsigned(splits) * 32), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu c{it};
            const auto sg = it.get_sub_group();
            const int t = c.bx() / n_head, hd = c.bx() % n_head, g = hd / per_kv, lane = c.tx() & 31, sp = c.tx() / 32;
            const int p = (int) ((at ? at[0] : pos) + t);
            const int32_t* sl = sel + size_t(t) * sel_stride;
            // what the token attends, in the keys' order: its first ns keys, its cnt selected ones, the nr from r0
            const int cnt = sl[0], ns = std::min(sink, p + 1), r0 = std::max(sink, p - recent + 1), nr = std::max(p - r0 + 1, 0);
            const int all = ns + cnt + nr, per = (all + splits - 1) / splits;
            const int lo = std::min(sp * per, all), hi = std::min(lo + per, all);
            const size_t row = size_t(c.bx()) * dim;
            const FV qv = *reinterpret_cast<const FV*>(q_ + row + lane * 4);
            const size_t head_at = size_t(g) * dim;
            FV ac(0.0f);
            float m = -INFINITY, l = 0.0f;
            for (int a = lo; a < hi; a += 2) {
                const bool two = a + 1 < hi;
                const int a1 = two ? a + 1 : a;
                const int k0 = a < ns ? a : a < ns + cnt ? sl[1 + a - ns] : r0 + (a - ns - cnt);
                const int k1 = a1 < ns ? a1 : a1 < ns + cnt ? sl[1 + a1 - ns] : r0 + (a1 - ns - cnt);
                const FV x0 = reinterpret_cast<const HV*>(kc + size_t(k0) * width + head_at)[lane].template convert<float>();
                const FV x1 = reinterpret_cast<const HV*>(kc + size_t(k1) * width + head_at)[lane].template convert<float>();
                float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) d0 = sycl::fma(qv[j], x0[j], d0), d1 = sycl::fma(qv[j], x1[j], d1);
                d0 = sycl::reduce_over_group(sg, d0, sycl::plus<float>()) * scale;
                d1 = two ? sycl::reduce_over_group(sg, d1, sycl::plus<float>()) * scale : -INFINITY;
                const float mn = sycl::fmax(m, sycl::fmax(d0, d1));
                const float keep = m == -INFINITY ? 0.0f : sycl::exp(m - mn);
                const float p0 = sycl::exp(d0 - mn), p1 = two ? sycl::exp(d1 - mn) : 0.0f;
                l = l * keep + p0 + p1;
                m = mn;
                const FV v0 = reinterpret_cast<const HV*>(vc + size_t(k0) * width + head_at)[lane].template convert<float>();
                const FV v1 = reinterpret_cast<const HV*>(vc + size_t(k1) * width + head_at)[lane].template convert<float>();
                ac = ac * keep + v0 * p0 + v1 * p1;
            }
            if (splits > 1) {
                if (lane == 0) lm[sp] = m, lm[splits + sp] = l;
#pragma unroll
                for (int j = 0; j < 4; ++j) lv[size_t(sp) * dim + lane * 4 + j] = ac[j];
                sync_block(it);
                if (sp != 0) return;
                float mx = -INFINITY;
                for (int k = 0; k < splits; ++k) mx = sycl::fmax(mx, float(lm[k]));
                l = 0.0f;
                ac = FV(0.0f);
                for (int k = 0; k < splits; ++k) {
                    const float mk = lm[k], w = mk == -INFINITY ? 0.0f : sycl::exp(mk - mx);
                    l += w * lm[splits + k];
#pragma unroll
                    for (int j = 0; j < 4; ++j) ac[j] += w * lv[size_t(k) * dim + lane * 4 + j];
                }
            }
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) out[row + lane * 4 + j] = ac[j] * inv;
        });
    });
}

}  // namespace strata::poly
