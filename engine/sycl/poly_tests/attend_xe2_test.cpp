// engine/sycl/poly_tests/attend_xe2_test.cpp - attend() for heads of 128 and 256 values over an fp16 cache on SYCL, the ESIMD
// kernel (attend_xe2.cpp) and attend_kernel(), against the host in double precision: 48 heads in 4 groups (Kolibri 1)
// and 32 in 8, 16 heads of 256 in 2 (Ornith), contexts from one key to 9,000, a sliding window in a ring, the position from the card.  The ESIMD
// kernel's worst error may be 1e-4 and its RMS error twice attend_kernel()'s.  Then a call's rows against each alone and
// a recording's room, bit for bit.  Other cards than Battlemage run attend_kernel() twice.
#include "../src/poly/attend_xe2.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const int keys = 9100, chunk = 8;
    int bad = 0, checks = 0;
    std::mt19937 g(11);
    std::normal_distribution<float> nd;
    struct Shape { int heads, kv, dim; };
    for (const auto& [heads, kv, dim] : {Shape{48, 4, 128}, Shape{32, 8, 128}, Shape{16, 2, 256}}) {
        const size_t row_n = size_t(kv) * dim, hrow = size_t(heads) * dim;
        std::vector<uint16_t> k(row_n * keys), v(k.size());
        for (auto* c : {&k, &v})
            for (auto& x : *c) x = sycl::bit_cast<uint16_t>(sycl::half(nd(g)));
        std::vector<float> qh(hrow * chunk);
        for (auto& x : qh) x = 1.5f * nd(g);
        auto* dk = sycl::malloc_device<uint16_t>(k.size(), q);
        auto* dv = sycl::malloc_device<uint16_t>(k.size(), q);
        auto* dq = sycl::malloc_device<float>(qh.size(), q);
        auto* dout = sycl::malloc_device<float>(qh.size(), q);
        auto* score = sycl::malloc_device<float>(size_t(chunk) * heads * keys, q);
        auto* at = sycl::malloc_device<long long>(1, q);
        q.memcpy(dk, k.data(), k.size() * 2).wait(), q.memcpy(dv, v.data(), k.size() * 2).wait(), q.memcpy(dq, qh.data(), qh.size() * 4).wait();
        const float scale = 1.0f / std::sqrt(float(dim));
        const auto run = [&](long long pos, int first, int rows, int window, int ring, int room) {
            if (room) q.memcpy(at, &pos, 8).wait();
            strata::poly::attend(dq + first * hrow, dk, dv, pos, rows, score, chunk, dout, dim, heads, kv, scale, nullptr, window, ring, false,
                                 room ? at : nullptr, room);
            std::vector<float> o(rows * hrow);
            q.memcpy(o.data(), dout, o.size() * 4).wait();
            return o;
        };
        for (const auto& [window, ring] : {std::pair{0, 0}, std::pair{1000, 0}, std::pair{1000, 1100}})
            for (long long pos : {0LL, 1LL, 63LL, 64LL, 400LL, 999LL, 1000LL, 2500LL, 9000LL}) {
                std::vector<double> ref(hrow);
                const long long lo = window && pos >= window ? pos - window + 1 : 0;
                for (int h = 0; h < heads; ++h) {
                    std::vector<double> s;
                    double mx = -1e300, sum = 0;
                    const auto place = [&](long long key) { return size_t(ring ? key % ring : key) * row_n + size_t(h / (heads / kv)) * dim; };
                    for (long long key = lo; key <= pos; ++key) {
                        double d = 0;
                        for (int i = 0; i < dim; ++i) d += double(qh[h * dim + i]) * float(sycl::bit_cast<sycl::half>(k[place(key) + i]));
                        s.push_back(d * scale), mx = std::max(mx, d * scale);
                    }
                    for (double& x : s) sum += x = std::exp(x - mx);
                    for (long long key = lo; key <= pos; ++key)
                        for (int i = 0; i < dim; ++i) ref[h * dim + i] += s[key - lo] / sum * float(sycl::bit_cast<sycl::half>(v[place(key) + i]));
                }
                double worst[2] = {}, rms[2] = {};
                std::vector<float> one;
                for (int esimd = 0; esimd < 2; ++esimd) {
                    strata::poly::xe2::attend_on() = esimd;
                    one = run(pos, 0, 1, window, ring, 0);
                    for (size_t i = 0; i < hrow; ++i) {
                        const double e = std::fabs(one[i] - ref[i]);
                        worst[esimd] = e <= worst[esimd] ? worst[esimd] : e, rms[esimd] += e * e / hrow;   // a NaN is kept
                    }
                }
                bool ok = worst[1] < 1e-4 && std::sqrt(rms[1]) <= 2 * std::sqrt(rms[0]) + 1e-8;
                bool same = true;   // the ESIMD kernel's rows alone, in company, with a room
                for (int rows : {3, 8}) {
                    const auto all = run(pos, 0, rows, window, ring, 0);
                    for (int t = 0; t < rows; ++t) {
                        const auto o = run(pos + t, t, 1, window, ring, 0);
                        int d = 0, w = 0;
                        for (size_t i = 0; i < hrow; ++i) if (std::memcmp(&o[i], &all[t * hrow + i], 4)) { if (!d++) w = int(i); }
                        if (d) std::printf("  rows %d row %d: %d differ, first at %d: %.9g %.9g\n", rows, t, d, w, o[w], all[t * hrow + w]);
                        same = same && !d;
                    }
                }
                const auto rec = run(pos, 0, 1, window, ring, window ? window : int(std::min<long long>(keys, pos + 700)));
                // (below some 40 keys the score buffer's contract has no room for a run, and attend_kernel() takes the call)
                same = same && (pos < 40 || !std::memcmp(rec.data(), one.data(), hrow * 4));
                ++checks, bad += !(ok && same);
                std::printf("%d heads, window %4d ring %4d, %4lld keys: worst %.1e, RMS %.1e (attend_kernel %.1e, %.1e); rows %s %s\n", heads, window, ring,
                            pos + 1, worst[1], std::sqrt(rms[1]), worst[0], std::sqrt(rms[0]), same ? "the same" : "DIFFER", ok && same ? "ok" : "FAIL");
            }
        if (heads == 48) {   // a prompt batch in a window, on the XMX engines: against the host, at usual and at peaked queries
            const int rows = 70;
            std::vector<float> qb(hrow * rows);
            auto* dqb = sycl::malloc_device<float>(qb.size(), q);
            auto* dob = sycl::malloc_device<float>(qb.size(), q);
            for (const float amp : {1.5f, 6.0f}) {
                for (auto& x : qb) x = amp * nd(g);
                q.memcpy(dqb, qb.data(), qb.size() * 4).wait();
                for (const auto& [window, ring] : {std::pair{1000, 0}, std::pair{1000, 1100}, std::pair{513, 583}, std::pair{40, 110}, std::pair{1 << 30, 0}})   // the last: all keys
                    for (long long pos : {0LL, 5LL, 480LL, 999LL, 2500LL, 9000LL}) {
                        const bool ran = strata::poly::xe2::window_batch(q, dqb, dk, dv, dob, scale, dim, heads, kv, window, ring, pos, rows);
                        std::vector<float> o(qb.size());
                        q.memcpy(o.data(), dob, o.size() * 4).wait();
                        double worst = 0, alone[2] = {};   // and attend()'s two kernels' for the same tokens one at a time
                        for (int t : {0, 1, 33, rows - 1}) {
                            std::vector<float> a[2] = {std::vector<float>(hrow), std::vector<float>(hrow)};
                            for (int esimd = 0; esimd < 2; ++esimd) {
                                strata::poly::xe2::attend_on() = esimd;
                                strata::poly::attend(dqb + t * hrow, dk, dv, pos + t, 1, score, chunk, dout, dim, heads, kv, scale, nullptr, window == 1 << 30 ? 0 : window, ring, false, nullptr, 0);
                                q.memcpy(a[esimd].data(), dout, hrow * 4).wait();
                            }
                            for (int h = 0; h < heads; h += 5) {
                                const long long p = pos + t, lo = p >= window ? p - window + 1 : 0;
                                const auto place = [&](long long key) { return size_t(ring ? key % ring : key) * row_n + size_t(h / (heads / kv)) * dim; };
                                std::vector<double> s, y(dim);
                                double mx = -1e300, sum = 0;
                                for (long long key = lo; key <= p; ++key) {
                                    double d = 0;
                                    for (int i = 0; i < dim; ++i) d += double(qb[t * hrow + h * dim + i]) * float(sycl::bit_cast<sycl::half>(k[place(key) + i]));
                                    s.push_back(d * scale), mx = std::max(mx, d * scale);
                                }
                                for (double& x : s) sum += x = std::exp(x - mx);
                                for (long long key = lo; key <= p; ++key)
                                    for (int i = 0; i < dim; ++i) y[i] += s[key - lo] / sum * float(sycl::bit_cast<sycl::half>(v[place(key) + i]));
                                for (int i = 0; i < dim; ++i) {
                                    const double e = std::fabs(y[i] - o[t * hrow + h * dim + i]);
                                    worst = e <= worst ? worst : e;
                                    for (int k = 0; k < 2; ++k) alone[k] = std::max(alone[k], std::fabs(y[i] - a[k][h * dim + i]));
                                }
                            }
                        }
                        const bool ok = !ran || worst < 3e-5;
                        ++checks, bad += !ok;
                        std::printf("a batch of %d, window %4d ring %4d, from %4lld, queries %.1f: worst %.1e (alone %.1e, %.1e) %s\n", rows, window, ring, pos, amp, worst, alone[0], alone[1],
                                    !ran ? "not this card" : ok ? "ok" : "FAIL");
                    }
            }
            sycl::free(dqb, q), sycl::free(dob, q);
        }
        if (dim == 256) {   // a prompt batch over all keys, on the XMX engines: against the host, an odd and an even number of rows
            for (const int rows : {69, 70})
                for (const float amp : {1.5f, 12.0f}) {
                    std::vector<float> qb(hrow * rows);
                    for (auto& x : qb) x = amp * nd(g);
                    auto* dqb = sycl::malloc_device<float>(qb.size(), q);
                    auto* dob = sycl::malloc_device<float>(qb.size() + hrow, q);
                    q.memcpy(dqb, qb.data(), qb.size() * 4).wait();
                    for (long long pos : {0LL, 1LL, 26LL, 480LL, 2500LL, 9000LL}) {
                        q.fill(dob, 77.0f, qb.size() + hrow).wait();
                        const bool ran = strata::poly::xe2::all_batch(q, dqb, dk, dv, pos, rows, heads, kv, dim, scale, dob);
                        std::vector<float> o(qb.size() + hrow);
                        q.memcpy(o.data(), dob, o.size() * 4).wait();
                        double worst = 0;
                        for (int t : {0, 1, 32, 33, rows - 1})
                            for (int h = 0; h < heads; h += 3) {
                                std::vector<double> sc, y(dim);
                                double mx = -1e300, sum = 0;
                                const auto place = [&](long long key) { return size_t(key) * row_n + size_t(h / (heads / kv)) * dim; };
                                for (long long key = 0; key <= pos + t; ++key) {
                                    double d = 0;
                                    for (int i = 0; i < dim; ++i) d += double(qb[t * hrow + h * dim + i]) * float(sycl::bit_cast<sycl::half>(k[place(key) + i]));
                                    sc.push_back(d * scale), mx = std::max(mx, d * scale);
                                }
                                for (double& x : sc) sum += x = std::exp(x - mx);
                                for (long long key = 0; key <= pos + t; ++key)
                                    for (int i = 0; i < dim; ++i) y[i] += sc[key] / sum * float(sycl::bit_cast<sycl::half>(v[place(key) + i]));
                                for (int i = 0; i < dim; ++i) {
                                    const double e = std::fabs(y[i] - o[t * hrow + h * dim + i]);
                                    worst = e <= worst ? worst : e;
                                }
                            }
                        bool past = true;   // nothing written past the last row
                        for (size_t i = qb.size(); i < o.size(); ++i) past = past && o[i] == 77.0f;
                        const bool ok = !ran || (worst < 3e-5 && past);
                        ++checks, bad += !ok;
                        std::printf("a batch of %d over all keys, from %4lld, queries %.1f: worst %.1e %s\n", rows, pos, amp, worst,
                                    !ran ? "not this card" : ok ? "ok" : "FAIL");
                    }
                    sycl::free(dqb, q), sycl::free(dob, q);
                }
        }
        for (void* p : {(void*) dk, (void*) dv, (void*) dq, (void*) dout, (void*) score, (void*) at}) sycl::free(p, q);
    }
    std::printf("attend_xe2_test: %d checks, %d failed\n", checks, bad);
    return bad != 0;
}
