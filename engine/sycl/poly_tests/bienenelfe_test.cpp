// engine/sycl/poly_tests/bienenelfe_test.cpp - Bienenelfe 1.1's sparse attention kernels (kernels.hpp, SYCL) against
// the host: the NVFP4 rounding bit for bit against ggml's, the blocks' keys, the pools and the selections against a
// sort on the host (the earlier key among equals), and the attention against sums in doubles; with and without a
// position read on the card.
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }
using namespace strata::poly;

namespace {

// ---- ggml's reference (ggml-impl.h, ggml-cpu/ops.cpp at llama.cpp PR 32891)
int rne(float x) {
    const int value = (int) std::floor(x);
    const float fraction = x - value;
    return fraction > 0.5f || (fraction == 0.5f && (value & 1)) ? value + 1 : value;
}
uint8_t to_e4m3(float x) {
    x = std::fabs(x);
    if (x == 0.0f) return 0;
    if (std::isinf(x) || x >= 448.0f) return 0x7E;
    if (x < 0.015625f) return (uint8_t) rne(x * 512.0f);
    int exp;
    const float mantissa = std::frexp(x, &exp) * 2.0f;
    int ee = exp + 6, em = rne((mantissa - 1.0f) * 8.0f);
    if (em == 8) em = 0, ee++;
    if (ee > 15 || (ee == 15 && em > 6)) return 0x7E;
    return (uint8_t) (ee << 3) | (uint8_t) em;
}
float from_e4m3(uint8_t x) {
    const uint32_t exp = (x >> 3) & 0xF, man = x & 0x7;
    if (exp == 0) return (float) man * (1.0f / 512.0f);
    const uint32_t u = ((exp + 120) << 23) | (man << 20);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float round_e2m1(float x) {
    const float ax = std::fabs(x);
    const float r = ax <= 0.25f ? 0.0f : ax < 0.75f ? 0.5f : ax <= 1.25f ? 1.0f : ax < 1.75f ? 1.5f :
                    ax <= 2.5f ? 2.0f : ax < 3.5f ? 3.0f : ax <= 5.0f ? 4.0f : 6.0f;
    return std::copysign(r, x);
}
void round_ref(const float* x, float* y, size_t n) {
    for (size_t i0 = 0; i0 < n; i0 += 16) {
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) amax = std::fmax(amax, std::fabs(x[i0 + j]));
        volatile float q6 = amax / 6.0f;
        const float scale = from_e4m3(to_e4m3(std::fmax(q6, 0.001953125f)));
        for (int j = 0; j < 16; ++j) {
            volatile float qu = x[i0 + j] / scale;
            volatile float pr = round_e2m1(qu) * scale;
            y[i0 + j] = pr;
        }
    }
}
uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }
float h2f(uint16_t h) { return (float) sycl::bit_cast<sycl::half>(h); }

int bad = 0, checks = 0;
void verdict(const char* what, bool ok, const char* more = "") {
    ++checks, bad += !ok;
    std::printf("%-58s %s %s\n", what, ok ? "ok" : "FAIL", more);
}

}  // namespace

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    std::mt19937 g(11);
    const auto dev = [&](size_t bytes) { return sycl::malloc_device(bytes, q); };
    const auto put = [&](void* d, const void* h, size_t bytes) { q.memcpy(d, h, bytes).wait(); };
    const auto get = [&](void* h, const void* d, size_t bytes) { q.wait(); q.memcpy(h, d, bytes).wait(); };

    // ---- nvfp4_round, bit for bit
    {
        const size_t n = 16 * 40000;
        std::vector<float> x(n), want(n), got(n);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> mag(-12.0f, 10.0f);
        for (size_t b = 0; b < n / 16; ++b) {
            const float m = std::exp2(mag(g));
            for (int j = 0; j < 16; ++j) x[b * 16 + j] = nd(g) * m;
            if (b % 7 == 0) {   // ties of the value code and of the scale's mantissa
                const float sc = from_e4m3((uint8_t) (8 + g() % 112));
                const float codes[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f, -0.25f, -2.5f, 0.0f, 6.5f, 1.0f, -5.0f, 3.0f, -6.0f};
                for (int j = 0; j < 16; ++j) x[b * 16 + j] = codes[j] * sc;
                x[b * 16 + 7] = (b % 14 ? 6.0f : 5.9f) * sc;   // the scale is sc either way
            }
            if (b % 97 == 0) for (int j = 0; j < 16; ++j) x[b * 16 + j] = 0.0f;
            if (b % 101 == 0) for (int j = 0; j < 16; ++j) x[b * 16 + j] *= 1e-4f;
            if (b % 103 == 0) for (int j = 0; j < 16; ++j) x[b * 16 + j] *= 1e4f;
        }
        round_ref(x.data(), want.data(), n);
        float* dx = (float*) dev(n * 4);
        put(dx, x.data(), n * 4);
        nvfp4_round(dx, dx, n, nullptr);
        get(got.data(), dx, n * 4);
        size_t diff = 0;
        for (size_t i = 0; i < n; ++i) diff += std::memcmp(&got[i], &want[i], 4) != 0 && !(got[i] == 0.0f && want[i] == 0.0f);
        char more[64];
        std::snprintf(more, sizeof more, "%zu of %zu values differ", diff, n);
        verdict("nvfp4_round against ggml's rounding", diff == 0, more);
        sycl::free(dx, q);
    }

    // ---- the sparse attention: a context of `ctx` keys, `rows` tokens from pos
    BieShape s;
    const int width = s.kv_heads * s.dim, hq = s.n_head * s.dim, stride = s.top_k + 1;
    const float w = 1.0f / (float(s.n_route) * std::sqrt(float(s.dim)));
    struct Case { int ctx, pos, rows; bool ties; float peak = 0.0f; };   // peak: the score of key 0, far above the others'
    for (const Case c : {Case{3000, 2500, 4, false}, Case{3000, 2180, 6, true}, Case{20000, 19990, 3, false}, Case{20000, 16395, 8, true}, Case{40000, 39999, 1, true},
                         Case{6000, 5960, 24, false}, Case{20000, 19960, 40, false},
                         Case{9000, 8480, 512, false}, Case{9000, 8900, 48, false, 8.0f}, Case{9000, 8900, 48, false, 11.0f},
                         Case{9000, 8900, 48, false, 16.0f}}) {
        const int ctx = c.ctx, rows = c.rows, pos = c.pos;
        std::vector<float> kf((size_t) ctx * width), vf(kf.size()), qf((size_t) rows * hq), qr(qf.size());
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const float codes[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        for (float& v : kf) v = c.ties ? codes[g() % 8] * (g() % 2 ? 1.0f : -1.0f) * 0.25f : nd(g);
        for (float& v : vf) v = nd(g);
        for (float& v : qf) v = c.ties ? codes[g() % 8] * (g() % 2 ? 1.0f : -1.0f) * 0.5f : nd(g) * 1.5f;
        // a peak: thousands of small weights that a half holds without its leading bit, or not at all
        if (c.peak > 0.0f)
            for (size_t i = 0; i < qf.size(); ++i) {
                const size_t hd = i % hq / s.dim;
                qf[i] = kf[hd / (s.n_head / s.kv_heads) * s.dim + i % s.dim] * c.peak / std::sqrt(float(s.dim));
            }
        // with ties: most keys score nothing with most heads, so that whole runs of keys are equal at zero
        if (c.ties)
            for (int j = 0; j < ctx; ++j)
                if (j % 3) for (int d = 0; d < s.dim; ++d) kf[(size_t) j * width + d] = 0.0f;
        round_ref(kf.data(), kf.data(), kf.size());
        round_ref(vf.data(), vf.data(), vf.size());
        round_ref(qf.data(), qr.data(), qf.size());
        std::vector<uint16_t> kh(kf.size()), vh(vf.size());
        for (size_t i = 0; i < kf.size(); ++i) kh[i] = f2h(kf[i]), vh[i] = f2h(vf[i]), kf[i] = h2f(kh[i]), vf[i] = h2f(vh[i]);

        // the host: scores with the kernel's order of sums, with and without a fused multiply-add
        const auto score = [&](const float* qt, const float* k, bool fused) {
            float sc = 0.0f;
            for (int h = 0; h < s.n_route; ++h) {
                const float* qh = qt + (size_t) h * s.dim;
                float d[4] = {0, 0, 0, 0};
                for (int i = 0; i < s.dim; ++i) d[i % 4] = fused ? std::fma(qh[i], k[i], d[i % 4]) : d[i % 4] + qh[i] * k[i];
                const float dd = std::fmax((d[0] + d[1]) + (d[2] + d[3]), 0.0f);
                sc = fused ? std::fma(dd, w, sc) : sc + dd * w;
            }
            return sc;
        };
        const int nb = (pos + rows) / s.block;
        std::vector<float> blk((size_t) std::max(nb, 1) * s.dim);
        for (int b = 0; b < nb; ++b) {
            for (int d = 0; d < s.dim; ++d) {
                float sum = 0.0f;
                for (int m = 0; m < s.block; ++m) sum += kf[(size_t) (b * s.block + m) * width + d];
                blk[(size_t) b * s.dim + d] = sum * (1.0f / s.block);
            }
            round_ref(&blk[(size_t) b * s.dim], &blk[(size_t) b * s.dim], s.dim);
        }
        const auto top = [&](const std::vector<float>& sc, int k) {   // the k best candidates, the earlier among equals
            std::vector<int> ids;
            for (int j = 0; j < (int) sc.size(); ++j) if (sc[j] >= 0.0f) ids.push_back(j);
            std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return sc[a] > sc[b]; });
            if ((int) ids.size() > k) ids.resize(k);
            std::sort(ids.begin(), ids.end());
            return ids;
        };
        std::vector<std::vector<float>> scores;   // the host's last scores, a token's keys
        const auto host = [&](bool fused, std::vector<std::vector<uint8_t>>& pools, std::vector<std::vector<int>>& sels) {
            pools.assign(rows, {}), sels.assign(rows, {}), scores.assign(rows, {});
            for (int t = 0; t < rows; ++t) {
                const int p = pos + t, seen = (p + 1) / s.block;
                const float* qt = &qr[(size_t) t * hq];
                std::vector<uint8_t>& in = pools[t];
                if (seen > s.pool_blocks) {
                    std::vector<float> bs(seen);
                    for (int b = 0; b < seen; ++b) bs[b] = score(qt, &blk[(size_t) b * s.dim], fused);
                    in.assign(seen, 0);
                    for (int b : top(bs, s.pool_blocks)) in[b] = 1;
                }
                const int n = std::max(p - s.recent + 1, 0);
                std::vector<float> sc(n, -1.0f);
                for (int j = s.sink; j < n; ++j)
                    if (in.empty() || in[j / s.block]) sc[j] = score(qt, &kf[(size_t) j * width], fused);
                sels[t] = top(sc, s.top_k);
                scores[t] = std::move(sc);
            }
        };

        uint16_t* dk = (uint16_t*) dev(kh.size() * 2);
        uint16_t* dv = (uint16_t*) dev(vh.size() * 2);
        float* dq = (float*) dev(qf.size() * 4);
        float* dqr = (float*) dev(qf.size() * 4);
        float* dblk = (float*) dev(blk.size() * 4);
        const int pool_rows = 64, pool_words = (ctx / s.block + 31) / 32;
        uint32_t* dpool = (uint32_t*) dev((size_t) pool_rows * pool_words * 4);
        const size_t work_floats = (size_t) rows * ctx * bie_select_floats(s);
        float* dscore = (float*) dev(work_floats * 4);
        int32_t* dsel = (int32_t*) dev((size_t) rows * stride * 4);
        float* dout = (float*) dev(qf.size() * 4);
        long long* dat = (long long*) dev(2 * sizeof(long long) * rows);
        put(dk, kh.data(), kh.size() * 2), put(dv, vh.data(), vh.size() * 2), put(dq, qf.data(), qf.size() * 4);
        nvfp4_round(dq, dqr, qf.size(), nullptr);

        for (int with_at = 0; with_at < 2; ++with_at) {
            std::vector<long long> hat(2 * rows);
            for (int t = 0; t < rows; ++t) hat[2 * t] = pos + t;
            put(dat, hat.data(), hat.size() * sizeof(long long));
            int room = 1024;
            while (room < pos + rows) room *= 2;
            room = std::min(room, ctx);
            // a recorded launch reads the position on the card and is sized for `room`: the host position it is given is not it
            const BieRows r{with_at ? 0 : pos, rows, with_at ? dat : nullptr, with_at ? room : 0};
            const bool pooled = (with_at ? room : pos + rows) / s.block > s.pool_blocks;
            q.fill(dblk, 0.0f, blk.size()).wait();
            q.fill(dpool, 0xa5a5a5a5u, (size_t) pool_rows * pool_words).wait();
            if (pooled) {
                bie_block_keys(dk, dblk, s, r, nullptr);
                bie_pool(dqr, dblk, dpool, pool_rows, pool_words, -1, dscore, s, r, nullptr);
            }
            bie_select(dqr, dk, pooled ? dpool : nullptr, pool_rows, pool_words, -1, dscore, work_floats, dsel, stride, s, r, nullptr);
            bie_attend(dq, dk, dv, dsel, stride, dout, 1.0f / std::sqrt(float(s.dim)), s, r, nullptr);
            if ((rows == 1 || rows >= 32) && std::getenv("BIE_TIME")) {   // a decoded token's launches, for the record
                const auto timed = [&](const char* name, auto&& f) {
                    q.wait();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < 50; ++i) f();
                    q.wait();
                    std::printf("  %s: %.0f us a call\n", name, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50);
                };
                timed("select", [&] { bie_select(dqr, dk, pooled ? dpool : nullptr, pool_rows, pool_words, -1, dscore, work_floats, dsel, stride, s, r, nullptr); });
                timed("attend", [&] { bie_attend(dq, dk, dv, dsel, stride, dout, 1.0f / std::sqrt(float(s.dim)), s, r, nullptr); });
                if (pooled) timed("block keys", [&] { bie_block_keys(dk, dblk, s, r, nullptr); });
                if (pooled) timed("pool", [&] { bie_pool(dqr, dblk, dpool, pool_rows, pool_words, -1, dscore, s, r, nullptr); });
            }
            std::vector<float> gblk(blk.size()), gout(qf.size());
            std::vector<uint32_t> gpool((size_t) pool_rows * pool_words);
            std::vector<int32_t> gsel((size_t) rows * stride);
            get(gblk.data(), dblk, gblk.size() * 4), get(gpool.data(), dpool, gpool.size() * 4);
            get(gsel.data(), dsel, gsel.size() * 4), get(gout.data(), dout, gout.size() * 4);

            char what[96], more[96];
            if (pooled && nb > 0) {
                size_t diff = 0;
                for (size_t i = 0; i < (size_t) nb * s.dim; ++i) diff += gblk[i] != blk[i];
                std::snprintf(what, sizeof what, "ctx %d pos %d rows %d at %d: block keys", ctx, pos, rows, with_at);
                std::snprintf(more, sizeof more, "%zu of %zu differ", diff, (size_t) nb * s.dim);
                verdict(what, diff == 0, more);
            }
            bool sel_ok = false, pool_ok = false;
            std::vector<std::vector<int>> keep_sels;
            int n_pooled = 0;
            for (int fused = 0; fused < 2 && !(sel_ok && pool_ok); ++fused) {
                std::vector<std::vector<uint8_t>> pools;
                std::vector<std::vector<int>> sels;
                host(fused != 0, pools, sels);
                sel_ok = pool_ok = true;
                n_pooled = 0;
                for (int t = 0; t < rows; ++t) {
                    const int32_t* sl = &gsel[(size_t) t * stride];
                    sel_ok &= sl[0] == (int) sels[t].size() && std::equal(sels[t].begin(), sels[t].end(), sl + 1);
                    if (pools[t].empty()) continue;
                    ++n_pooled;
                    const uint32_t* bits = &gpool[(size_t) ((pos + t) % pool_rows) * pool_words];
                    for (int b = 0; b < (int) pools[t].size(); ++b) pool_ok &= ((bits[b >> 5] >> (b & 31)) & 1u) == pools[t][b];
                }
                if (sel_ok && pool_ok) std::snprintf(more, sizeof more, "(%d pooled, %s sums)", n_pooled, fused ? "fused" : "plain");
            }
            // A batch's products are oneMKL's, other sums than the host's: the keys may differ where their scores are
            // the cut's but for the rounding.
            if (!sel_ok && pool_ok && !with_at && rows >= 16) {
                int moved = 0;
                double off = 0.0;
                sel_ok = true;
                for (int t = 0; t < rows; ++t) {
                    const int32_t* sl = &gsel[(size_t) t * stride];
                    std::vector<std::vector<uint8_t>> pools;
                    std::vector<std::vector<int>> sels;
                    if (t == 0) host(false, pools, sels), keep_sels = sels;
                    const std::vector<int>& want = keep_sels[t];
                    sel_ok &= sl[0] == (int) want.size() && std::is_sorted(sl + 1, sl + 1 + sl[0]);
                    if (!sel_ok || want.empty()) continue;
                    float cut = INFINITY;
                    for (int j : want) cut = std::fmin(cut, scores[t][j]);
                    std::vector<int> got(sl + 1, sl + 1 + sl[0]), d;
                    std::set_symmetric_difference(got.begin(), got.end(), want.begin(), want.end(), std::back_inserter(d));
                    for (int j : d) {
                        const bool cand = j >= 0 && j < (int) scores[t].size() && scores[t][j] >= 0.0f;
                        sel_ok &= cand;
                        if (cand) off = std::max(off, (double) std::fabs(scores[t][j] - cut));
                    }
                    moved += (int) d.size();
                }
                sel_ok &= off <= 2e-5;
                if (sel_ok) std::snprintf(more, sizeof more, "(%d pooled; %d keys at the cut differ, by %.2g at most)", n_pooled, moved, off);
            }
            if (!(sel_ok && pool_ok)) std::snprintf(more, sizeof more, "sel %d pool %d", sel_ok, pool_ok);
            std::snprintf(what, sizeof what, "ctx %d pos %d rows %d at %d: pools and selections", ctx, pos, rows, with_at);
            verdict(what, sel_ok && pool_ok, more);

            // the attention over the card's own selection, in doubles
            double worst = 0.0;
            for (int t = 0; t < rows; ++t) {
                const int p = pos + t;
                const int32_t* sl = &gsel[(size_t) t * stride];
                std::vector<int> att;
                for (int j = 0; j < std::min(s.sink, p + 1); ++j) att.push_back(j);
                for (int a = 0; a < sl[0]; ++a) att.push_back(sl[1 + a]);
                for (int j = std::max(s.sink, p - s.recent + 1); j <= p; ++j) att.push_back(j);
                for (int hd = 0; hd < s.n_head; hd += 7) {
                    const int kvh = hd / (s.n_head / s.kv_heads);
                    const float* qh = &qf[(size_t) t * hq + (size_t) hd * s.dim];
                    std::vector<double> sc(att.size());
                    double m = -1e300;
                    for (size_t a = 0; a < att.size(); ++a) {
                        double d = 0.0;
                        for (int i = 0; i < s.dim; ++i) d += (double) qh[i] * kf[(size_t) att[a] * width + kvh * s.dim + i];
                        sc[a] = d / std::sqrt((double) s.dim);
                        m = std::max(m, sc[a]);
                    }
                    double l = 0.0;
                    for (double& v : sc) v = std::exp(v - m), l += v;
                    for (int i = 0; i < s.dim; ++i) {
                        double o = 0.0;
                        for (size_t a = 0; a < att.size(); ++a) o += sc[a] * vf[(size_t) att[a] * width + kvh * s.dim + i];
                        worst = std::max(worst, std::fabs(o / l - (double) gout[(size_t) t * hq + (size_t) hd * s.dim + i]));
                    }
                }
            }
            std::snprintf(what, sizeof what, "ctx %d pos %d rows %d at %d: attention", ctx, pos, rows, with_at);
            std::snprintf(more, sizeof more, "largest difference %.3g", worst);
            verdict(what, worst < 2e-4, more);
        }
        for (void* p : {(void*) dk, (void*) dv, (void*) dq, (void*) dqr, (void*) dblk, (void*) dpool, (void*) dscore, (void*) dsel, (void*) dout, (void*) dat})
            sycl::free(p, q);
    }
    std::printf("%d checks, %d failed\n", checks, bad);
    return bad != 0;
}
