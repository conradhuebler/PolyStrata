// engine/sycl/poly_tests/kolibri_fused_test.cpp - the launches Kolibri 1's decoded token has in one (kernels.hpp, SYCL)
// against the launches they replace, bit for bit, for 1 and 3 tokens, and the router's ESIMD product against
// gemv_f32()'s.  Then times both.
#include "../src/poly/mmvq_xe2.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }
using namespace strata::poly;
using namespace strata::kernels;

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    std::mt19937 g(3);
    int bad = 0, checks = 0;
    const auto buf = [&](size_t n, float s) {
        std::normal_distribution<float> d(0.0f, s);
        std::vector<float> h(n);
        for (float& v : h) v = d(g);
        float* p = sycl::malloc_device<float>(n, q);
        q.memcpy(p, h.data(), n * 4).wait();
        return p;
    };
    struct Out { void* p; size_t bytes; };
    // `outs` hold the same bytes before each run; their contents after both must agree
    const auto both = [&](const char* what, std::vector<Out> outs, const std::function<void()>& one, const std::function<void()>& many) {
        std::vector<std::vector<char>> before, a, b;
        const auto read = [&](std::vector<std::vector<char>>& to) {
            for (auto& o : outs) to.emplace_back(o.bytes), q.memcpy(to.back().data(), o.p, o.bytes).wait();
        };
        const auto put = [&] { for (size_t i = 0; i < outs.size(); ++i) q.memcpy(outs[i].p, before[i].data(), outs[i].bytes).wait(); };
        read(before), one(), q.wait(), read(a), put(), many(), q.wait(), read(b);
        size_t diff = 0;
        for (size_t i = 0; i < outs.size(); ++i)
            for (size_t k = 0; k < outs[i].bytes; ++k) diff += a[i][k] != b[i][k];
        const auto time = [&](const std::function<void()>& f) {
            double best = 1e9;
            for (int r = 0; r < 8; ++r) {
                const auto t = std::chrono::steady_clock::now();
                for (int i = 0; i < 200; ++i) f();
                q.wait();
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 200);
            }
            return best;
        };
        const double t1 = time(one), t2 = time(many);
        put();   // else a residual that grew in the timing would hide a sum's last bits
        ++checks, bad += diff != 0;
        for (size_t i = 0; diff && i < outs.size(); ++i) {
            size_t d = 0;
            for (size_t k = 0; k < outs[i].bytes; ++k) d += a[i][k] != b[i][k];
            if (d) std::printf("  output %zu: %zu bytes\n", i, d);
        }
        std::printf("%-44s %6zu bytes differ  %5.1f us, one by one %5.1f  %s\n", what, diff, t1, t2, diff ? "FAIL" : "ok");
    };
    const int n = 2560, ff = 512, heads = 48, kv = 4, dim = 128, used = 6;
    const float eps = 1e-6f;
    float *x = buf(3 * 6144, 2.0f), *x2 = buf(3 * 6144, 1.0f), *w1 = buf(n, 1.0f), *w2 = buf(n, 1.0f), *r = buf(3 * n, 3.0f), *y = buf(3 * 6144, 1.0f), *tmp = buf(3 * 6144, 1.0f);
    float *ex = buf(3 * used * n, 0.5f), *wts = buf(3 * used, 0.5f), *acc = buf(3 * n, 1.0f), *kx = buf(3 * 512, 1.0f), *vx = buf(3 * 512, 1.0f), *ky = buf(3 * 512, 1.0f);
    float *mat = buf(size_t(n) * 384, 0.05f), *out = buf(4 * 384, 1.0f);
    auto* xq = sycl::malloc_device<uint8_t>(3 * 6144 / 32 * 36, q);
    q.memset(xq, 0, 3 * 6144 / 32 * 36).wait();
    const int cap = 600;
    auto *kc = sycl::malloc_device<uint16_t>(size_t(cap) * 512, q), *vc = sycl::malloc_device<uint16_t>(size_t(cap) * 512, q);
    q.memset(kc, 0, size_t(cap) * 1024).wait(), q.memset(vc, 0, size_t(cap) * 1024).wait();
    auto* at = sycl::malloc_device<long long>(2, q);
    for (int rows : {1, 3}) {
        const std::string t = ", " + std::to_string(rows) + (rows > 1 ? " tokens" : " token");
        for (float limit : {10.0f, INFINITY})
            both(("activation and rounding" + t).c_str(), {{xq, size_t(rows) * ff / 32 * 36}}, [&] { swiglu_clamp_q8(x, x2, xq, rows * ff, limit, nullptr); },
                 [&] { swiglu_clamp(x, x2, tmp, rows * ff, limit, nullptr); native_quantize_q8_1(tmp, xq, rows * ff, 1, nullptr); });
        both(("experts' activation and rounding" + t).c_str(), {{xq, size_t(rows) * used * ff / 32 * 36}}, [&] { swiglu_clamp_q8_rows(ex, xq, ff, rows * used, 10.0f, nullptr); },
             [&] { swiglu_clamp_rows(ex, tmp, ff, rows * used, 10.0f, nullptr); native_quantize_q8_1(tmp, xq, rows * used * ff, 1, nullptr); });
        const std::vector<Out> all = {{r, size_t(rows) * n * 4}, {y, size_t(rows) * n * 4}, {xq, size_t(rows) * n / 32 * 36}};
        const auto plain = [&](auto&& f) { return [&, f] { xe2::on() = false, f(), xe2::on() = true; }; };
        both(("norm, sum, norm, rounding" + t).c_str(), all, [&] { norm_add_norm_q8(x, w1, r, w2, y, xq, tmp, n, rows, eps, nullptr); },
             plain([&] { rms_norm(x, w1, tmp, n, rows, eps, nullptr); native_add_rms_norm_q8_1(r, tmp, w2, y, xq, n, rows, eps, sum_threads(n), nullptr); }));
        both(("experts' sum, norm, sum" + t).c_str(), {{r, size_t(rows) * n * 4}}, [&] { moe_sum_norm_add(ex, wts, acc, w1, r, tmp, n, used, rows, eps, nullptr); },
             plain([&] { moe_sum(ex, wts, acc, n, used, rows, nullptr); rms_norm(acc, w1, tmp, n, rows, eps, nullptr); axpy(tmp, 1.0f, r, rows * n, true, nullptr); }));
        for (float* add : {x, (float*) nullptr}) {
            const auto f = [&, add] { native_add_rms_norm_q8_1(r, add, w2, y, xq, n, rows, eps, sum_threads(n), nullptr); };
            both(((add ? "sum, norm, rounding" : "norm, rounding") + t).c_str(), all, f, plain(f));
        }
        for (const auto& [pos, rot, ring] : {std::tuple{400LL, 128, 0}, std::tuple{100000LL, 128, 599}, std::tuple{37LL, 0, 0}}) {
            const long long h[2] = {pos, pos};
            q.memcpy(at, h, 16).wait();
            both(("norms, turns and caches" + t).c_str(), {{y, size_t(rows) * 6144 * 4}, {kc, size_t(cap) * 1024}, {vc, size_t(cap) * 1024}},
                 [&] { attn_norm_store(x, w1, y, kx, w2, kc, vx, vc, dim, heads, kv, rot, 0.93f, rows, eps, at, ring, nullptr); },
                 [&] {
                     head_norm_rope(x, dim, w1, y, dim, heads, rot, 0.93f, 0, rows, eps, nullptr, nullptr, nullptr, 1, at + 1);
                     head_norm_rope(kx, dim, w2, ky, dim, kv, rot, 0.93f, 0, rows, eps, nullptr, nullptr, nullptr, 1, at + 1);
                     store_f16_at(ky, kc, 512, at, rows, ring, nullptr), store_f16_at(vx, vc, 512, at, rows, ring, nullptr);
                 });
        }
    }
    {   // a quotient next to a half may round to the other code, one in some 70 million: at most 3 of these 7.7, by a step
        const int many = 3000;
        float *big = buf(size_t(many) * n, 2.0f), *by = buf(size_t(many) * n, 1.0f);
        auto* bq = sycl::malloc_device<uint8_t>(size_t(many) * n / 32 * 36, q);
        std::vector<uint8_t> a(size_t(many) * n / 32 * 36), b(a.size());
        for (bool esimd : {false, true}) {
            xe2::on() = esimd;
            native_add_rms_norm_q8_1(big, nullptr, w2, by, bq, n, many, eps, sum_threads(n), nullptr);
            q.wait(), q.memcpy(esimd ? a.data() : b.data(), bq, a.size()).wait();
        }
        size_t diff = 0;
        bool step = true;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] != b[i]) ++diff, step = step && i % 36 >= 4 && std::abs(int(int8_t(a[i])) - int(int8_t(b[i]))) == 1;
        const bool ok = diff <= 3 && step;
        ++checks, bad += !ok;
        std::printf("%-44s %6zu bytes differ  %s\n", "norm, rounding, 3000 rows", diff, ok ? "ok" : "FAIL");
    }
    // Ornith: 2048 values, the shared expert's gate; the delta net (16 key and 32 value heads of 128)
    for (int rows : {1, 3}) {
        const int m = 2048, H = 32, K = 16, C = (2 * K + H) * dim, D = H * dim;
        const std::string t = ", " + std::to_string(rows) + (rows > 1 ? " tokens" : " token");
        const auto plain = [&](auto&& f) { return [&, f] { xe2::on() = false, f(), xe2::on() = true; }; };
        float *gate = buf(3, 1.0f), *a0 = buf(size_t(rows) * m, 1.0f), *e8 = buf(size_t(rows) * 8 * m, 0.5f), *w8 = buf(size_t(rows) * 8, 0.2f), *r2 = buf(size_t(rows) * m, 3.0f);
        both(("Ornith's gate" + t).c_str(), {{gate, size_t(rows) * 4}}, [&] { gate_sigmoid(w1, x, gate, m, rows, nullptr); },
             [&] { gemv_f32(w1, x, gate, m, 1, 1, rows, nullptr); float* one = tmp; q.fill(one, 1.0f, rows); mul_sigmoid(one, gate, 1, rows, 1, true, nullptr); q.memcpy(gate, one, size_t(rows) * 4); });
        both(("Ornith's activation, rounding and gate" + t).c_str(), {{gate, size_t(rows) * 4}, {xq, size_t(rows) * ff / 32 * 36}},
             [&] { swiglu_gate_q8(x, x2, xq, rows * ff, 10.0f, w1, x, gate, m, rows, nullptr); },
             [&] { swiglu_clamp_q8(x, x2, xq, rows * ff, 10.0f, nullptr); gate_sigmoid(w1, x, gate, m, rows, nullptr); });
        both(("attention's gates and rounding" + t).c_str(), {{xq, size_t(rows) * 4 * 256 / 32 * 36}}, [&] { mul_sigmoid_q8(x, x2, xq, 256, rows * 4, 512, nullptr); },
             [&] { q.memcpy(tmp, x, size_t(rows) * 1024 * 4); mul_sigmoid(tmp, x2, 256, rows * 4, 512, false, nullptr); native_quantize_q8_1(tmp, xq, rows * 1024, 1, nullptr); });
        {
            long long* at = sycl::malloc_device<long long>(2, q);
            const long long h[2] = {77, 91};
            q.memcpy(at, h, 16).wait();
            both(("gated norms, turns and caches" + t).c_str(), {{y, size_t(rows) * 1024 * 4}, {kc, size_t(cap) * 1024}, {vc, size_t(cap) * 1024}},
                 [&] { attn_norm_store(x, w1, y, kx, w2, kc, vx, vc, 256, 4, 2, 64, 0.93f, rows, eps, at, 0, nullptr, 512); },
                 [&] {
                     head_norm_rope(x, 512, w1, y, 256, 4, 64, 0.93f, 0, rows, eps, nullptr, nullptr, nullptr, 1, at + 1);
                     head_norm_rope(kx, 256, w2, ky, 256, 2, 64, 0.93f, 0, rows, eps, nullptr, nullptr, nullptr, 1, at + 1);
                     store_f16_at(ky, kc, 512, at, rows, 0, nullptr), store_f16_at(vx, vc, 512, at, rows, 0, nullptr);
                 });
            q.wait(), sycl::free(at, q);
        }
        const std::vector<Out> all = {{r2, size_t(rows) * m * 4}, {y, size_t(rows) * m * 4}, {xq, size_t(rows) * m / 32 * 36}};
        const auto f = [&] { q.memcpy(tmp, a0, size_t(rows) * m * 4); moe_sum_gate_add_norm_q8(e8, w8, tmp, gate, r2, w2, y, xq, m, 8, rows, eps, nullptr); };
        const auto g1 = [&] { q.memcpy(tmp, a0, size_t(rows) * m * 4); moe_sum_gate_add_norm_q8(e8, w8, tmp, gate, r2, nullptr, nullptr, nullptr, m, 8, rows, eps, nullptr); };
        both(("gate, experts, sum, norm, rounding" + t).c_str(), all, f, plain(f));
        both(("gate, experts, sum" + t).c_str(), {{r2, size_t(rows) * m * 4}}, g1, plain(g1));
        for (float* add : {x, (float*) nullptr}) {
            const auto h = [&, add] { native_add_rms_norm_q8_1(r2, add, w2, y, xq, m, rows, eps, sum_threads(m), nullptr); };
            both(("2048 values: " + std::string(add ? "sum, norm, rounding" : "norm, rounding") + t).c_str(), all, h, plain(h));
        }
        float *px = buf(size_t(rows) * C, 1.0f), *past = buf(size_t(C) * 3, 1.0f), *cw = buf(size_t(C) * 4, 0.5f), *qkv = buf(size_t(rows) * C, 1.0f);
        float *al = buf(size_t(rows) * H, 1.0f), *be = buf(size_t(rows) * H, 1.0f), *al0 = buf(size_t(rows) * H, 1.0f), *be0 = buf(size_t(rows) * H, 1.0f), *dt = buf(H, 1.0f), *av = buf(H, 1.0f);
        q.parallel_for(sycl::range<1>(H), [=](sycl::id<1> i) { av[i] = -sycl::fabs(av[i]); }).wait();
        const size_t ss = size_t(H) * dim * dim, stride = ss + size_t(C) * 3;
        float *st = buf(ss, 0.1f), *z = buf(size_t(rows) * D, 1.0f), *on = buf(dim, 1.0f), *go = buf(size_t(rows) * D, 1.0f), *snap = buf(stride * 2, 1.0f);
        const unsigned bits = rows > 1 ? 3u : 0u;
        float* sn = bits ? snap : nullptr;
        const auto fresh = [&] { q.memcpy(al, al0, size_t(rows) * H * 4), q.memcpy(be, be0, size_t(rows) * H * 4); };
        both(("the delta net" + t).c_str(), {{past, size_t(C) * 12}, {st, ss * 4}, {go, size_t(rows) * D * 4}, {xq, size_t(rows) * D / 32 * 36}, {qkv, size_t(rows) * C * 4}, {snap, stride * 8}},
             [&] { fresh(); gdn_decode_q8(px, past, cw, qkv, al, be, dt, av, st, z, on, go, xq, dim, H, K, rows, eps, nullptr, sn ? sn + ss : nullptr, sn, stride, bits); },
             [&] {
                 fresh(), conv4_silu(px, past, cw, qkv, C, rows, nullptr, sn ? sn + ss : nullptr, stride, bits);
                 gdn_step(qkv, al, be, dt, av, st, z, on, go, dim, H, K, rows, eps, nullptr, sn, stride, bits);
                 native_quantize_q8_1(go, xq, D, rows, nullptr);
             });
    }
    float* many = buf(size_t(4) * n, 1.0f);
    for (int in : {n, 2048})   // Ornith's router has 2048 inputs and 256 outputs
        for (int rows : {1, 2, 4}) {
            const int to = in == n ? 384 : 256;
            const std::string what = "router product, " + std::to_string(in) + " inputs, " + std::to_string(rows) + " rows";
            both(what.c_str(), {{out, size_t(to) * rows * 4}}, [&] { xe2::on() = true; gemv_f32(mat, many, out, in, to, to, rows, nullptr); },
                 [&] { xe2::on() = false; gemv_f32(mat, many, out, in, to, to, rows, nullptr); xe2::on() = true; });
        }
    // a prompt batch's conv4_silu(), 16 rows a work-item, against batches of up to 63 rows, one work-item a channel
    for (const int rows : {64, 100, 515}) {
        const int C = 96;
        float *x = buf(size_t(rows) * C, 1.0f), *w = buf(size_t(C) * 4, 1.0f), *st = buf(size_t(C) * 3, 1.0f), *y = buf(size_t(rows) * C, 1.0f);
        both(("conv4_silu blocks " + std::to_string(rows)).c_str(), {{st, size_t(C) * 12}, {y, size_t(rows) * C * 4}},
             [=] { conv4_silu(x, st, w, y, C, rows, nullptr); },
             [=] {
                 for (int r = 0; r < rows; r += 63) conv4_silu(x + size_t(r) * C, st, w, y + size_t(r) * C, C, std::min(63, rows - r), nullptr);
             });
    }
    std::printf("kolibri_fused_test: %d checks, %d failed\n", checks, bad);
    return bad != 0;
}
