// engine/sycl/poly_tests/nemochonk_test.cpp - Mistral 5 Nano's kernels (src/poly/nemochonk_kernels.cpp) against plain
// host loops on random inputs of the model's shapes.  Exit 0: every check passed.
#include "../src/poly/mmvq_xe2.hpp"
#include "poly/mmq.hpp"
#include "poly/nemochonk_kernels.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void* stream); }
namespace strata::poly { size_t mmq_halves_at(int64_t rows, int64_t cols); }
namespace nc = strata::poly::nemochonk;

namespace {
sycl::queue& Q() { return strata::gpu::sycl_queue(nullptr); }
std::mt19937 rng(7);
int failed = 0, checks = 0;

std::vector<float> rnd(size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
template <class T> struct Dv {   // a device copy of a host vector
    T* p;
    size_t n;
    explicit Dv(const std::vector<T>& v) : p(sycl::malloc_device<T>(v.size(), Q())), n(v.size()) { Q().memcpy(p, v.data(), n * sizeof(T)).wait(); }
    explicit Dv(size_t n_) : p(sycl::malloc_device<T>(n_, Q())), n(n_) { Q().memset(p, 0, n * sizeof(T)).wait(); }
    ~Dv() { Q().wait(); sycl::free(p, Q()); }
    Dv(const Dv&) = delete;
    std::vector<T> host() const { std::vector<T> v(n); Q().memcpy(v.data(), p, n * sizeof(T)).wait(); return v; }
};
void near(const char* what, const std::vector<float>& got, const std::vector<float>& want, double tol) {
    double dd = 0.0, ww = 0.0;
    bool finite = true;
    for (size_t i = 0; i < want.size(); ++i) {
        finite = finite && std::isfinite(got[i]);
        dd += double(got[i] - want[i]) * double(got[i] - want[i]);
        ww += double(want[i]) * double(want[i]);
    }
    const double rel = std::sqrt(dd / std::max(ww, 1e-30));
    const bool ok = finite && rel <= tol && ww > 0.0;
    ++checks, failed += !ok;
    std::printf("%-34s rel. error %.2e (limit %.0e) %s\n", what, rel, tol, ok ? "ok" : "FAIL");
}
void same(const char* what, bool ok) {
    ++checks, failed += !ok;
    std::printf("%-34s %s\n", what, ok ? "ok" : "FAIL");
}
float sqrelu(float x, float lim) { const float t = std::tanh(x / lim) * lim; return t > 0 ? t * t : 0.0f; }
float silu(float x) { return x / (1.0f + std::exp(-x)); }
uint16_t half(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }
float unhalf(uint16_t h) { return float(sycl::bit_cast<sycl::half>(h)); }
std::vector<uint16_t> halves(const std::vector<float>& v) {
    std::vector<uint16_t> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = half(v[i]);
    return h;
}
struct B80 { uint16_t d; int8_t q[32]; };
struct B81 { uint16_t d, s; int8_t q[32]; };
std::vector<B80> q80(const std::vector<float>& v) {
    std::vector<B80> b(v.size() / 32);
    for (size_t i = 0; i < b.size(); ++i) {
        float m = 0;
        for (int j = 0; j < 32; ++j) m = std::max(m, std::fabs(v[i * 32 + j]));
        const float d = m / 127.0f;
        b[i].d = half(d);
        for (int j = 0; j < 32; ++j) b[i].q[j] = (int8_t) std::lround(v[i * 32 + j] / d);
    }
    return b;
}
std::vector<float> un81(const std::vector<uint8_t>& raw) {
    const auto* b = reinterpret_cast<const B81*>(raw.data());
    std::vector<float> v(raw.size() / 36 * 32);
    for (size_t i = 0; i < v.size(); ++i) v[i] = unhalf(b[i / 32].d) * b[i / 32].q[i % 32];
    return v;
}

// v's halves in xq are those Mmq::quantize() writes there for the rows of floats x
void same_halves(const char* what, const Dv<uint8_t>& xq, const float* x, int rows, int cols) {
    const size_t at = strata::poly::mmq_halves_at(rows, cols), n = size_t(rows) * cols;
    Dv<uint8_t> want(at + n * 2);
    strata::poly::Mmq::quantize(x, nullptr, want.p, 8, cols, cols, rows, nullptr);
    const auto a = xq.host(), b = want.host();
    size_t other = 0, first = n;
    for (size_t i = 0; i < n; ++i) {
        const bool d = std::memcmp(a.data() + at + 2 * i, b.data() + at + 2 * i, 2) != 0;
        if (d && !other) first = i;
        other += d;
    }
    if (other) {
        uint16_t u, w;
        std::memcpy(&u, a.data() + at + 2 * first, 2), std::memcpy(&w, b.data() + at + 2 * first, 2);
        std::printf("  %zu of %zu halves differ, the first at %zu: %04x, quantize %04x\n", other, n, first, u, w);
    }
    same(what, other == 0);
}

void streams3() {
    const int n = 3072;
    for (int rows : {1, 5}) {
        const auto r = rnd(size_t(rows) * 3 * n), up = rnd(size_t(rows) * n), ex = rnd(size_t(rows) * n), mix = rnd(9), w = rnd(3), wa = rnd(3),
                   wm = rnd(3), na = rnd(n), nm = rnd(n);
        auto read = [&](const std::vector<float>& R, const std::vector<float>& W, int t, int d) {
            float s = 0;
            for (int k = 0; k < 3; ++k) s += W[k] * R[(size_t(t) * 3 + k) * n + d];
            return s;
        };
        auto normed = [&](const std::vector<float>& R, const std::vector<float>& W, const std::vector<float>& N) {
            std::vector<float> y(size_t(rows) * n);
            for (int t = 0; t < rows; ++t) {
                double ss = 0;
                for (int d = 0; d < n; ++d) ss += double(read(R, W, t, d)) * read(R, W, t, d);
                for (int d = 0; d < n; ++d) y[size_t(t) * n + d] = float(read(R, W, t, d) / std::sqrt(ss / n + 1e-6)) * N[d];
            }
            return y;
        };
        auto written = [&](const std::vector<float>* e) {
            auto y = r;
            for (int t = 0; t < rows; ++t)
                for (int d = 0; d < n; ++d)
                    for (int k = 0; k < 3; ++k) {
                        float s = w[k] * (up[size_t(t) * n + d] + (e ? (*e)[size_t(t) * n + d] : 0.0f));
                        for (int j = 0; j < 3; ++j) s += mix[k * 3 + j] * r[(size_t(t) * 3 + j) * n + d];
                        y[(size_t(t) * 3 + k) * n + d] = s;
                    }
            return y;
        };
        Dv<float> dr(r), dup(up), dex(ex), dmix(mix), dw(w), dwa(wa), dwm(wm), dna(na), dnm(nm), x(size_t(rows) * n), s(size_t(rows) * n);
        Dv<uint8_t> xq(size_t(rows) * n / 32 * 36), sq(size_t(rows) * n / 32 * 36);
        nc::hc3_pre_norm(dr.p, dwa.p, dna.p, dwm.p, dnm.p, x.p, s.p, xq.p, n, rows, 1e-6f, nullptr, sq.p);
        near("hc3_pre_norm", x.host(), normed(r, wa, na), 1e-5);
        near("hc3_pre_norm shortcut", s.host(), normed(r, wm, nm), 1e-5);
        near("hc3_pre_norm q8", un81(xq.host()), normed(r, wa, na), 1e-2);
        near("hc3_pre_norm shortcut q8", un81(sq.host()), normed(r, wm, nm), 1e-2);
        nc::hc3_head_norm(dr.p, dwa.p, dna.p, x.p, n, rows, 1e-6f, nullptr);
        near("hc3_head_norm", x.host(), normed(r, wa, na), 1e-5);
        nc::hc3_write_ffn_norm(dr.p, dmix.p, dw.p, dup.p, dwa.p, dna.p, x.p, xq.p, n, rows, 1e-6f, nullptr);
        near("hc3_write_ffn_norm r", dr.host(), written(nullptr), 1e-5);
        near("hc3_write_ffn_norm x", x.host(), normed(written(nullptr), wa, na), 1e-5);
        {   // the same rows with the halves in the Q8_1 rows' place
            const size_t N = size_t(rows) * n, bytes = strata::poly::mmq_halves_at(rows, n) + N * 2;
            Dv<uint8_t> ha(bytes), hb(bytes);
            Dv<float> r3(r), r4(r), xa(N), sa(N);
            nc::hc3_pre_norm(r3.p, dwa.p, dna.p, dwm.p, dnm.p, x.p, s.p, xq.p, n, rows, 1e-6f, nullptr, sq.p);
            nc::hc3_pre_norm_half(r3.p, dwa.p, dna.p, dwm.p, dnm.p, xa.p, sa.p, ha.p, n, rows, 1e-6f, nullptr, hb.p);
            same("hc3_pre_norm_half floats", xa.host() == x.host() && sa.host() == s.host());
            same_halves("hc3_pre_norm_half", ha, x.p, rows, n);
            same_halves("hc3_pre_norm_half shortcut", hb, s.p, rows, n);
            nc::hc3_write_ffn_norm(r3.p, dmix.p, dw.p, dup.p, dwa.p, dna.p, x.p, xq.p, n, rows, 1e-6f, nullptr);
            nc::hc3_write_ffn_norm_half(r4.p, dmix.p, dw.p, dup.p, dwa.p, dna.p, xa.p, ha.p, n, rows, 1e-6f, nullptr);
            same("hc3_write_ffn_norm_half floats", r3.host() == r4.host() && xa.host() == x.host());
            same_halves("hc3_write_ffn_norm_half", ha, x.p, rows, n);
            nc::sqrelu_clamp(dup.p, x.p, int(N), 16.0f, nullptr);
            nc::sqrelu_half(dup.p, ha.p, rows, n, 16.0f, nullptr);
            same_halves("sqrelu_half", ha, x.p, rows, n);
        }
        Dv<float> dr2(r);
        nc::hc3_write(dr2.p, dmix.p, dw.p, dup.p, n, rows, nullptr, dex.p);
        near("hc3_write extra", dr2.host(), written(&ex), 1e-5);
        const auto b = rnd(n, 0.1f);
        Dv<float> db(b);
        strata::poly::layer_norm(dup.p, dna.p, db.p, x.p, n, rows, 1e-5f, nullptr);
        std::vector<float> ln(size_t(rows) * n);
        for (int t = 0; t < rows; ++t) {
            double m = 0, v = 0;
            for (int d = 0; d < n; ++d) m += up[size_t(t) * n + d];
            m /= n;
            for (int d = 0; d < n; ++d) v += (up[size_t(t) * n + d] - m) * (up[size_t(t) * n + d] - m);
            for (int d = 0; d < n; ++d) ln[size_t(t) * n + d] = float((up[size_t(t) * n + d] - m) / std::sqrt(v / n + 1e-5)) * na[d] + b[d];
        }
        near("layer_norm", x.host(), ln, 1e-5);
    }
}

void gdp() {
    const int H = 24, D = 128, R = 3;
    for (const auto& [rows, V] : std::vector<std::pair<int, int>>{{1, 128}, {7, 128}, {40, 128}, {40, 64}, {33, 64}}) {   // the model's: 64
        auto q = rnd(size_t(rows) * H * D, 0.1f), k = rnd(size_t(rows) * R * H * D, 0.1f), v = rnd(size_t(rows) * R * H * V), al = rnd(size_t(rows) * H),
             be = rnd(size_t(rows) * R * H), dt = rnd(H), a = rnd(H), s = rnd(size_t(H) * V * D);
        for (float& x : a) x = -std::fabs(x) * 0.1f;
        Dv<float> dq(q), dk(k), dv(v), dal(al), dbe(be), ddt(dt), da(a), ds(s), o(size_t(rows) * H * V), sn(2 * s.size());
        const unsigned snaps = rows == 1 ? 1u : 0b0100100u;
        nc::gdp_recurrence(dq.p, dk.p, dv.p, dal.p, dbe.p, ddt.p, da.p, ds.p, o.p, rows, H, D, V, R, 0, nullptr, sn.p, s.size(), snaps);
        if (rows == 40) {   // a batch's kernel against two batches of the few tokens' one
            Dv<float> s2(s), o2(size_t(rows) * H * V);
            for (int t = 0; t < rows; t += 20)
                nc::gdp_recurrence(dq.p + size_t(t) * H * D, dk.p + size_t(t) * R * H * D, dv.p + size_t(t) * R * H * V, dal.p + size_t(t) * H,
                                   dbe.p + size_t(t) * R * H, ddt.p, da.p, s2.p, o2.p + size_t(t) * H * V, 20, H, D, V, R, 0, nullptr);
            near("gdp_recurrence batch", o.host(), o2.host(), 1e-5);
            near("gdp_recurrence batch state", ds.host(), s2.host(), 1e-5);
        }
        std::vector<float> want(size_t(rows) * H * V), snap;
        for (int t = 0; t < rows; ++t) {
            for (int h = 0; h < H; ++h)
                for (int j = 0; j < V; ++j) {
                    float* c = &s[(size_t(h) * V + j) * D];
                    for (int u = 0; u < R; ++u) {
                        const float* kr = &k[(size_t(t) * R + u) * H * D + size_t(h) * D];
                        if (u == 0) {
                            const float g = std::exp(std::log1p(std::exp(al[size_t(t) * H + h] + dt[h])) * a[h]);
                            for (int i = 0; i < D; ++i) c[i] *= g;
                        }
                        double sk = 0;
                        for (int i = 0; i < D; ++i) sk += double(c[i]) * kr[i];
                        const float d = float(v[(size_t(t) * R + u) * H * V + size_t(h) * V + j] - sk) / (1.0f + std::exp(-be[(size_t(t) * R + u) * H + h]));
                        for (int i = 0; i < D; ++i) c[i] += kr[i] * d;
                    }
                    double y = 0;
                    for (int i = 0; i < D; ++i) y += double(c[i]) * q[(size_t(t) * H + h) * D + i];
                    want[(size_t(t) * H + h) * V + j] = float(y);
                }
            if (t < 32 && (snaps & (1u << t))) snap.insert(snap.end(), s.begin(), s.end());
        }
        near("gdp_recurrence out", o.host(), want, 1e-5);
        near("gdp_recurrence state", ds.host(), s, 1e-5);
        near("gdp_recurrence snapshots", sn.host(), snap, 1e-5);
        const auto gate = rnd(want.size()), nw = rnd(size_t(H) * V);
        Dv<float> dg(gate), dn(nw), dw(want), y(want.size());
        Dv<uint8_t> yq(want.size() / 32 * 36);
        nc::gdp_gate_norm_q8(dw.p, dg.p, dn.p, y.p, yq.p, rows, H, V, 1e-6f, nullptr);
        std::vector<float> gn(want.size());
        for (int b = 0; b < rows * H; ++b) {
            double ss = 0;
            for (int i = 0; i < V; ++i) { const double z = want[size_t(b) * V + i] * silu(gate[size_t(b) * V + i]); ss += z * z; }
            for (int i = 0; i < V; ++i) gn[size_t(b) * V + i] = float(want[size_t(b) * V + i] * silu(gate[size_t(b) * V + i]) / std::sqrt(ss / V + 1e-6)) * nw[size_t(b % H) * V + i];
        }
        near("gdp_gate_norm", y.host(), gn, 1e-5);
        near("gdp_gate_norm q8", un81(yq.host()), gn, 1e-2);
        const size_t hat = strata::poly::mmq_halves_at(rows, H * V);
        Dv<uint8_t> yh(hat + want.size() * 2);
        nc::gdp_gate_norm_half(dw.p, dg.p, dn.p, yh.p, rows, H, V, 1e-6f, nullptr);
        same_halves("gdp_gate_norm_half", yh, y.p, rows, H * V);
        if (rows >= 32) {   // a batch's convolution, activation and norms in one launch, twice: the state goes on
            const int qn = H * D, kn = R * H * D, vn = R * H * V, C = qn + kn + vn;
            const auto xa = rnd(size_t(rows) * C), st = rnd(size_t(C) * 3), cw = rnd(size_t(C) * 4);
            Dv<float> dx(xa), s1(st), s2(st), dcw(cw), o1(xa.size()), o2(xa.size());
            const size_t rq = size_t(rows) * qn, rk = size_t(rows) * kn;
            bool took = true;
            for (int k = 0; k < 2; ++k) {
                strata::poly::conv4_silu(dx.p, s1.p, dcw.p, o1.p, qn, rows, nullptr);
                strata::poly::conv4_silu(dx.p + rq, s1.p + 3 * qn, dcw.p + 4 * qn, o1.p + rq, kn, rows, nullptr);
                strata::poly::conv4_silu(dx.p + rq + rk, s1.p + 3 * (qn + kn), dcw.p + 4 * (qn + kn), o1.p + rq + rk, vn, rows, nullptr);
                nc::l2_norm_rows(o1.p, rows * H, D, 1e-6f, 0.25f, nullptr);
                nc::l2_norm_rows(o1.p + rq, rows * R * H, D, 1e-6f, 1.0f, nullptr);
                took = took && nc::gdp_conv_norm_batch(dx.p, dx.p + rq, dx.p + rq + rk, s2.p, dcw.p, o2.p, H, R * H, D, vn, rows, 1e-6f, 0.25f, 1.0f, nullptr);
            }
            same("gdp_conv_norm_batch taken", took);
            near("gdp_conv_norm_batch", o2.host(), o1.host(), 1e-5);
            same("gdp_conv_norm_batch state", s1.host() == s2.host());
        }
    }
    const int V = 128;
    // the convolution of a token and the norms of q and k
    const int qc = H * D, kc = R * H * D, vc = R * H * V;
    const auto x = rnd(qc + kc + vc), st = rnd(3 * x.size()), w = rnd(4 * x.size());
    Dv<float> dx(x), ds(st), dw(w), o(x.size());
    nc::gdp_conv3_silu_decode(dx.p, dx.p + qc, dx.p + qc + kc, ds.p, ds.p + 3 * qc, ds.p + 3 * (qc + kc), dw.p, dw.p + 4 * qc, dw.p + 4 * (qc + kc), o.p,
                              o.p + qc, o.p + qc + kc, qc, kc, vc, nullptr);
    std::vector<float> y(x.size()), s2(st.size());
    for (size_t c = 0; c < x.size(); ++c) {
        y[c] = silu(st[3 * c] * w[4 * c] + st[3 * c + 1] * w[4 * c + 1] + st[3 * c + 2] * w[4 * c + 2] + x[c] * w[4 * c + 3]);
        s2[3 * c] = st[3 * c + 1], s2[3 * c + 1] = st[3 * c + 2], s2[3 * c + 2] = x[c];
    }
    near("gdp_conv3_silu_decode", o.host(), y, 1e-5);
    same("gdp_conv3_silu_decode state", ds.host() == s2);
    nc::l2_norm_qk_decode(o.p, o.p + qc, H, R * H, D, 1e-6f, 0.5f, 2.0f, nullptr);
    for (int r = 0; r < H + R * H; ++r) {
        double ss = 0;
        for (int i = 0; i < D; ++i) ss += double(y[size_t(r) * D + i]) * y[size_t(r) * D + i];
        for (int i = 0; i < D; ++i) y[size_t(r) * D + i] *= float((r < H ? 0.5 : 2.0) / std::sqrt(ss + 1e-6));
    }
    near("l2_norm_qk_decode", o.host(), y, 1e-5);
    {   // both in one launch, and the recurrence with the gate: the bits of the launches they stand for
        Dv<float> s1(st), o1(x.size());
        nc::gdp_conv3_norm_decode(dx.p, dx.p + qc, dx.p + qc + kc, s1.p, dw.p, o1.p, H, R * H, D, vc, 1e-6f, 0.5f, 2.0f, nullptr);
        same("gdp_conv3_norm_decode bits", o1.host() == o.host() && s1.host() == ds.host());
        const int V2 = 64;
        const auto q = rnd(H * D, 0.1f), k = rnd(R * H * D, 0.1f), v = rnd(R * H * V2), al = rnd(H), be = rnd(R * H), dt = rnd(H), gt = rnd(H * V2),
                   nw = rnd(H * V2), s0 = rnd(size_t(H) * V2 * D);
        auto a = rnd(H);
        for (float& z : a) z = -std::fabs(z) * 0.1f;
        Dv<float> dq(q), dk(k), dv(v), dal(al), dbe(be), ddt(dt), da(a), dg(gt), dn(nw), sa(s0), sb(s0), oa(H * V2), ya(H * V2), yb(H * V2);
        Dv<uint8_t> qa(H * V2 / 32 * 36), qb(H * V2 / 32 * 36);
        nc::gdp_recurrence(dq.p, dk.p, dv.p, dal.p, dbe.p, ddt.p, da.p, sa.p, oa.p, 1, H, D, V2, R, 0, nullptr);
        nc::gdp_gate_norm_q8(oa.p, dg.p, dn.p, ya.p, qa.p, 1, H, V2, 1e-6f, nullptr);
        same("gdp_recurrence_gate_q8 runs", nc::gdp_recurrence_gate_q8(dq.p, dk.p, dv.p, dal.p, dbe.p, ddt.p, da.p, sb.p, dg.p, dn.p, yb.p, qb.p, H, D, V2, R, 1e-6f, nullptr));
        same("gdp_recurrence_gate_q8 bits", ya.host() == yb.host() && sa.host() == sb.host() && qa.host() == qb.host());
        const std::mt19937 before = rng;   // the checks after this one keep their numbers
        for (int T : {2, 3, 4}) for (unsigned snaps : {0u, (1u << T) - 1u, 1u}) {   // a window's tokens, with the states after them
            const size_t vch = size_t(R) * H * V2, ch = size_t(H + R * H) * D + vch, qch = size_t(H) * D, kch = size_t(R) * H * D, gs = size_t(H) * V2 * D;
            Dv<float> xq_(rnd(qch * T)), xk(rnd(kch * T)), xv(rnd(vch * T)), cw(rnd(ch * 4, 0.3f)), c1(rnd(ch * 3)), c2(c1.host()), oa1(ch * T), ob1(ch * T);
            Dv<float> n1(std::vector<float>(ch * 3 * T, 7.0f)), n2(std::vector<float>(ch * 3 * T, 7.0f));
            float* const sn1 = snaps ? n1.p : nullptr;
            float* const sn2 = snaps ? n2.p : nullptr;
            const size_t st3 = ch * 3;
            strata::poly::conv4_silu(xq_.p, c1.p, cw.p, oa1.p, int(qch), T, nullptr, sn1, st3, snaps);
            strata::poly::conv4_silu(xk.p, c1.p + 3 * qch, cw.p + 4 * qch, oa1.p + T * qch, int(kch), T, nullptr, sn1 ? sn1 + 3 * qch : nullptr, st3, snaps);
            strata::poly::conv4_silu(xv.p, c1.p + 3 * (qch + kch), cw.p + 4 * (qch + kch), oa1.p + T * (qch + kch), int(vch), T, nullptr, sn1 ? sn1 + 3 * (qch + kch) : nullptr, st3, snaps);
            nc::l2_norm_rows(oa1.p, T * H, D, 1e-6f, 0.5f, nullptr);
            nc::l2_norm_rows(oa1.p + T * qch, T * R * H, D, 1e-6f, 1.0f, nullptr);
            nc::gdp_conv3_norm_decode(xq_.p, xk.p, xv.p, c2.p, cw.p, ob1.p, H, R * H, D, int(vch), 1e-6f, 0.5f, 1.0f, nullptr, T, sn2, st3, snaps);
            const std::string what = std::to_string(T) + " tokens, snapshots " + std::to_string(snaps);
            same(("gdp_conv3_norm_decode bits, " + what).c_str(), oa1.host() == ob1.host() && c1.host() == c2.host() && n1.host() == n2.host());
            Dv<float> al2(rnd(size_t(H) * T)), be2(rnd(size_t(R) * H * T)), g2(rnd(size_t(H) * V2 * T)), s1(s0), s2(s0), o2(size_t(H) * V2 * T), y1(size_t(H) * V2 * T), y2(size_t(H) * V2 * T);
            Dv<float> m1(std::vector<float>(gs * T, 7.0f)), m2(std::vector<float>(gs * T, 7.0f));
            Dv<uint8_t> q1(size_t(H) * V2 * T / 32 * 36), q2(size_t(H) * V2 * T / 32 * 36);
            const float *qn = oa1.p, *kn = oa1.p + T * qch, *vn = oa1.p + T * (qch + kch);
            nc::gdp_recurrence(qn, kn, vn, al2.p, be2.p, ddt.p, da.p, s1.p, o2.p, T, H, D, V2, R, 0, nullptr, snaps ? m1.p : nullptr, gs, snaps);
            nc::gdp_gate_norm_q8(o2.p, g2.p, dn.p, y1.p, q1.p, T, H, V2, 1e-6f, nullptr);
            const bool ran = nc::gdp_recurrence_gate_q8(qn, kn, vn, al2.p, be2.p, ddt.p, da.p, s2.p, g2.p, dn.p, y2.p, q2.p, H, D, V2, R, 1e-6f, nullptr, T, snaps ? m2.p : nullptr, gs, snaps);
            same(("gdp_recurrence_gate_q8 bits, " + what).c_str(), ran && y1.host() == y2.host() && s1.host() == s2.host() && q1.host() == q2.host() && m1.host() == m2.host());
        }
        rng = before;
    }
}

void decode_moe() {
    const int L = 768, N = 3072, E = 512, nc_ = 7;
    const auto go = rnd(size_t(10) * L), cpu = rnd(L), nw = rnd(L), w = rnd(10);
    std::vector<float> lat(L);
    double ss = 0;
    for (int d = 0; d < L; ++d) {
        lat[d] = cpu[d];
        for (int j = 0; j < nc_; ++j) lat[d] += w[j] * go[size_t(j) * L + d];
        ss += double(lat[d]) * lat[d];
    }
    for (int d = 0; d < L; ++d) lat[d] *= float(1.0 / std::sqrt(ss / L + 1e-6)) * nw[d];
    Dv<float> dgo(go), dcpu(cpu), dnw(nw), o(L);
    Dv<uint8_t> oq(L / 32 * 36);
    nc::decode_moe_combine_norm(dgo.p, w.data(), nc_, dcpu.p, dnw.p, o.p, L, 1e-6f, nullptr);
    near("decode_moe_combine_norm", o.host(), lat, 1e-5);
    nc::decode_moe_combine_norm_q8(dgo.p, w.data(), nc_, dcpu.p, dnw.p, oq.p, L, 1e-6f, nullptr);
    near("decode_moe_combine_norm_q8", un81(oq.host()), lat, 1e-2);
    const auto up = q80(rnd(size_t(N) * L, 0.02f));
    const auto r = rnd(size_t(3) * N), fo = rnd(N), mix = rnd(9), wm = rnd(3);
    Dv<B80> dup(up);
    Dv<float> dr(r), dfo(fo), dmix(mix), dwm(wm);
    same("decode_moe_combine_latent_hc3 runs", nc::decode_moe_combine_latent_hc3(dgo.p, w.data(), nc_, dcpu.p, dnw.p, dup.p, dr.p, dfo.p, dmix.p, dwm.p, nullptr, N, L, 1e-6f, nullptr));
    auto r2 = r;
    for (int i = 0; i < N; ++i) {
        double u = fo[i];
        for (int d = 0; d < L; ++d) { const B80& b = up[(size_t(i) * L + d) / 32]; u += double(unhalf(b.d)) * b.q[d % 32] * lat[d]; }
        for (int k = 0; k < 3; ++k) r2[size_t(k) * N + i] = float(mix[k * 3] * r[i] + mix[k * 3 + 1] * r[N + i] + mix[k * 3 + 2] * r[2 * N + i] + wm[k] * u);
    }
    near("decode_moe_combine_latent_hc3", dr.host(), r2, 1e-2);
    const auto gate = rnd(size_t(E) * N, 0.02f), x = rnd(N);
    const auto down = q80(rnd(size_t(L) * N, 0.02f));
    Dv<float> dg(gate), dx(x), rl(E + L);
    Dv<B80> dd(down);
    Dv<uint8_t> xq(N / 32 * 36);
    strata::kernels::native_quantize_q8_1(dx.p, xq.p, N, 1, nullptr);
    float* host = sycl::malloc_host<float>(E + L, Q());
    same("decode_router_latent runs", nc::decode_router_latent(dg.p, dd.p, dx.p, xq.p, rl.p, N, E, L, nullptr, host));
    std::vector<float> want(E + L);
    for (int i = 0; i < E + L; ++i) {
        double s = 0;
        for (int d = 0; d < N; ++d) {
            if (i < E) s += double(gate[size_t(i) * N + d]) * x[d];
            else { const B80& b = down[(size_t(i - E) * N + d) / 32]; s += double(unhalf(b.d)) * b.q[d % 32] * x[d]; }
        }
        want[i] = float(s);
    }
    const auto g = rl.host();
    near("decode_router_latent", g, want, 1e-2);
    near("decode_router_latent router", std::vector<float>(g.begin(), g.begin() + E), std::vector<float>(want.begin(), want.begin() + E), 1e-5);
    same("decode_router_latent host copy", std::memcmp(host, g.data(), g.size() * 4) == 0);
    Dv<float> rl2(E + L);
    Dv<uint8_t> la(L / 32 * 36), lb(L / 32 * 36);
    strata::kernels::native_quantize_q8_1(rl.p + E, la.p, L, 1, nullptr);
    nc::decode_router_latent(dg.p, dd.p, dx.p, xq.p, rl2.p, N, E, L, nullptr, nullptr, lb.p);
    auto qa = la.host(), qb = lb.host();
    for (size_t i = 0; i < qa.size(); i += 36) qa[i + 2] = qb[i + 2] = qa[i + 3] = qb[i + 3] = 0;   // the blocks' sums, added in another order
    same("decode_router_latent rounded bits", rl2.host() == g && qa == qb);
    sycl::free(host, Q());
}

void attention() {
    const int H = 16, D = 256;
    struct Case { int pos, rows, top; float peak; };   // peak: the queries' size, a few keys with all the weight at 16
    for (const auto& [pos, rows, top, peak] : std::vector<Case>{{0, 1, 64, 2}, {40, 1, 64, 2}, {500, 1, 64, 2}, {40, 40, 64, 2}, {300, 9, 64, 2},
             {0, 70, 64, 2}, {40, 100, 64, 2}, {500, 64, 64, 2}, {500, 64, 75, 16}, {0, 64, 64, 16}, {3000, 40, 2048, 2}, {3000, 40, 2048, 8}, {2030, 40, 2048, 16}}) {
        const int n = pos + rows;
        const auto K = halves(rnd(size_t(n) * D)), V = halves(rnd(size_t(n) * D)), IK = halves(rnd(size_t(n) * 128));
        const auto qv = rnd(size_t(rows) * H * D, peak), iq = rnd(size_t(rows) * 4 * 128), iw = rnd(size_t(rows) * 4);
        Dv<uint16_t> dk(K), dv(V), dik(IK);
        Dv<float> dq(qv), diq(iq), diw(iw), sc(size_t(rows) * n), sc2(size_t(rows) * n), o(size_t(rows) * H * D);
        Dv<int32_t> sel(size_t(rows) * top);
        nc::idx_score4(diq.p, diw.p, dik.p, sc.p, n, rows, pos, 0.05f, nullptr);
        nc::idx_score_f16(diq.p, diw.p, dik.p, sc2.p, n, 128, 4, pos, rows, 0.05f, nullptr);
        std::vector<float> want(size_t(rows) * n);
        for (int t = 0; t < rows; ++t)
            for (int p = 0; p <= pos + t; ++p) {
                double s = 0;
                for (int h = 0; h < 4; ++h) {
                    double d = 0;
                    for (int j = 0; j < 128; ++j) d += double(iq[(size_t(t) * 4 + h) * 128 + j]) * unhalf(IK[size_t(p) * 128 + j]);
                    s += std::max(d, 0.0) * iw[size_t(t) * 4 + h] * 0.05;
                }
                want[size_t(t) * n + p] = float(s);
            }
        near("idx_score4", sc.host(), want, 1e-5);
        near("idx_score_f16", sc2.host(), want, 1e-5);
        nc::idx_topk(sc.p, n, sel.p, top, top, pos, rows, nullptr);
        const auto sh = sc.host();
        const auto got = sel.host();
        bool ok = true;
        for (int t = 0; t < rows; ++t) {
            std::vector<int> ix(size_t(pos + t + 1));
            std::iota(ix.begin(), ix.end(), 0);
            std::stable_sort(ix.begin(), ix.end(), [&](int a, int b) { return sh[size_t(t) * n + a] > sh[size_t(t) * n + b]; });
            if ((int) ix.size() > top) ix.resize(top);
            std::sort(ix.begin(), ix.end());
            ix.resize(top, -1);
            ok = ok && std::equal(ix.begin(), ix.end(), got.begin() + size_t(t) * top);
        }
        same("idx_topk", ok);
        const int dense = std::clamp(top - pos, 0, rows);
        Dv<float> part(size_t(H) * 32 * (D + 2));
        nc::attend(dq.p, dk.p, dv.p, sel.p, top, top, dense, pos, rows, H, D, 1.0f / 16, o.p, part.p, nullptr);
        std::vector<float> y(size_t(rows) * H * D);
        for (int t = 0; t < rows; ++t)
            for (int h = 0; h < H; ++h) {
                const float* q = &qv[(size_t(t) * H + h) * D];
                std::vector<int> ks;
                if (t < dense) for (int p = 0; p <= pos + t; ++p) ks.push_back(p);
                else for (int i = 0; i < top; ++i) if (got[size_t(t) * top + i] >= 0) ks.push_back(got[size_t(t) * top + i]);
                std::vector<double> d(ks.size());
                double mx = -1e30, l = 0;
                for (size_t i = 0; i < ks.size(); ++i) {
                    for (int j = 0; j < D; ++j) d[i] += double(q[j]) * unhalf(K[size_t(ks[i]) * D + j]) / 16;
                    mx = std::max(mx, d[i]);
                }
                for (double& e : d) l += e = std::exp(e - mx);
                for (int j = 0; j < D; ++j) {
                    double s = 0;
                    for (size_t i = 0; i < ks.size(); ++i) s += d[i] * unhalf(V[size_t(ks[i]) * D + j]);
                    y[(size_t(t) * H + h) * D + j] = float(s / l);
                }
            }
        near("attend", o.host(), y, 1e-4);
    }
}

// the grouped experts: MXFP4 matrices of the experts' shapes, against the values they decode to
void experts() {
    const int L = 768, F = 4096, n_mats = 3;
    static const float e2m1[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const std::vector<int32_t> bounds{0, 5, 38, 47}, ids{3, 0, 1, 7, 2};
    const int rows = bounds.back();
    for (const auto& [out, in] : std::vector<std::pair<int, int>>{{F, L}, {L, F}}) {
        const size_t mat = size_t(out) * in / 32 * 17, step = (mat + 255) / 256 * 256;
        std::vector<uint8_t> w(step * n_mats);
        std::vector<float> f(size_t(n_mats) * out * in);
        for (int m = 0; m < n_mats; ++m)
            for (size_t b = 0; b < size_t(out) * in / 32; ++b) {
                uint8_t* p = &w[step * m + b * 17];
                p[0] = uint8_t(118 + rng() % 6);
                for (int i = 0; i < 16; ++i) p[1 + i] = uint8_t(rng());
                for (int i = 0; i < 32; ++i) {
                    const int c = i < 16 ? p[1 + i] & 15 : p[1 + i - 16] >> 4;
                    f[size_t(m) * out * in + b * 32 + i] = std::ldexp((c & 8 ? -1.0f : 1.0f) * e2m1[c & 7], p[0] - 127);
                }
            }
        const auto x = rnd(size_t(rows) * in);
        const std::vector<int64_t> at{int64_t(step) * 2, 0, int64_t(step)};
        Dv<uint8_t> dw(w), xq(strata::poly::Mmq::q8_bytes(rows, in));
        Dv<float> dx(x), y(size_t(rows) * out);
        Dv<int32_t> db(bounds);
        Dv<int64_t> da(at);
        const bool had = strata::kernels::xe2::prompt_on();
        for (const bool esimd : {false, true}) for (const bool act : {false, true}) {   // Mmq's kernel, xe2::mxfp4_grouped()
            strata::kernels::xe2::prompt_on() = had && esimd;
            if (act) nc::sqrelu_i8_quantize_q8(dx.p, rows, in, xq.p, 16.0f, nullptr);
            else nc::i8_quantize_q8(dx.p, nullptr, in, rows, in, xq.p, nullptr);
            same("gemm_iq_i8_grouped runs", strata::kernels::gemm_iq_i8_grouped(39, dw.p, 0, out, in, xq.p, rows, db.p, n_mats, 33, nullptr, y.p, out, nullptr, nullptr, da.p));
            std::vector<float> want(size_t(rows) * out);
            for (int m = 0; m < n_mats; ++m)
                for (int r = bounds[m]; r < bounds[m + 1]; ++r)
                    for (int i = 0; i < out; ++i) {
                        double s = 0;
                        const float* wr = &f[(size_t(at[m] / int64_t(step)) * out + i) * in];
                        for (int j = 0; j < in; ++j) s += double(wr[j]) * (act ? sqrelu(x[size_t(r) * in + j], 16.0f) : x[size_t(r) * in + j]);
                        want[size_t(r) * out + i] = float(s);
                    }
            near(esimd ? act ? "experts ESIMD, squared ReLU" : "experts ESIMD" : act ? "experts, squared ReLU" : "experts", y.host(), want, 1e-3);
            if (esimd && !act && in == L) {   // the product with its activation in one, and rows by ids
                Dv<uint8_t> two(strata::poly::Mmq::q8_bytes(rows, out)), one(strata::poly::Mmq::q8_bytes(rows, out));
                nc::sqrelu_i8_quantize_q8(y.p, rows, out, two.p, 16.0f, nullptr);
                if (strata::kernels::gemm_iq_i8_grouped_sqrelu(39, dw.p, out, in, xq.p, rows, db.p, n_mats, 33, one.p, 16.0f, nullptr, da.p)) {
                    const auto a = one.host(), b = two.host();
                    std::vector<float> fa(size_t(rows) * out), fb(fa.size());
                    for (size_t i = 0; i < fa.size(); ++i) {
                        fa[i] = unhalf(reinterpret_cast<const uint16_t*>(a.data())[i]), fb[i] = unhalf(reinterpret_cast<const uint16_t*>(b.data())[i]);
                    }
                    near("experts ESIMD, the activation in the product", fa, fb, 1e-3);
                    Dv<int32_t> pick(ids);
                    nc::i8_quantize_q8(dx.p, pick.p, in, int(ids.size()), in, two.p, nullptr);
                    const auto c = two.host(), all = xq.host();
                    bool ok = true;
                    for (size_t i = 0; i < ids.size(); ++i) ok = ok && !std::memcmp(&c[i * in * 2], &all[size_t(ids[i]) * in * 2], size_t(in) * 2);
                    same("experts ESIMD, rows by ids", ok);
                }
            }
        }
        strata::kernels::xe2::prompt_on() = had;
    }
    const auto delta = rnd(size_t(5) * L), rw = rnd(5), base = rnd(size_t(3) * L);
    Dv<float> dd(delta), dw(rw), o(base);
    Dv<int32_t> off(std::vector<int32_t>{0, 2, 2, 5}), ix(std::vector<int32_t>{4, 1, 0, 2, 3});
    nc::gqa_reduce(dd.p, off.p, ix.p, dw.p, 3, L, o.p, nullptr);
    auto want = base;
    const int own[5] = {0, 0, 2, 2, 2}, src[5] = {4, 1, 0, 2, 3};
    for (int i = 0; i < 5; ++i) for (int d = 0; d < L; ++d) want[size_t(own[i]) * L + d] += rw[i] * delta[size_t(src[i]) * L + d];
    near("gqa_reduce", o.host(), want, 1e-5);
    const auto z = rnd(4096, 10.0f);
    Dv<float> dz(z), zo(z.size());
    Dv<uint8_t> zq(z.size() / 32 * 36);
    std::vector<float> sr(z.size());
    for (size_t i = 0; i < z.size(); ++i) sr[i] = sqrelu(z[i], 16.0f);
    nc::sqrelu_clamp(dz.p, zo.p, int(z.size()), 16.0f, nullptr);
    near("sqrelu_clamp", zo.host(), sr, 1e-5);
    nc::sqrelu_q8_1(dz.p, zq.p, int(z.size()), 16.0f, nullptr);
    near("sqrelu_q8_1", un81(zq.host()), sr, 1e-2);
}

// Battlemage's ESIMD products (mmvq_xe2.cpp) give the bits of mmvq.cpp's: random codes, scales and inputs
void xe2_bits() {
    using namespace strata::kernels;
    if (!xe2::on()) return;
    const auto run = [&](const char* what, size_t n, auto&& go) {
        Dv<float> a(n), b(n);
        go(a.p);
        xe2::on() = false;
        go(b.p);
        xe2::on() = true;
        const auto x = a.host(), y = b.host();
        size_t diff = 0;
        for (size_t i = 0; i < n; ++i) diff += std::memcmp(&x[i], &y[i], 4) != 0;
        if (diff) std::printf("  %zu of %zu sums differ, first %g / %g\n", diff, n, x[0], y[0]);
        same(what, diff == 0);
    };
    {
        const int n_out[6] = {3072, 9216, 4608, 1536, 24, 72};
        int total = 0;
        for (int o : n_out) total += o;
        Dv<B80> w(q80(rnd(size_t(total) * 3072, 0.02f)));
        Dv<float> x(rnd(3072));
        Dv<uint8_t> xq(3072 / 32 * 36);
        native_quantize_q8_1(x.p, xq.p, 3072, 1, nullptr);
        run("ESIMD Q8_0, six matrices", total, [&](float* y) {
            NativeMmvqMany m{};
            m.count = 6;
            for (int i = 0, at = 0; i < 6; at += n_out[i++])
                m.w[i] = w.p + size_t(at) * 96, m.x_q8_1[i] = xq.p, m.y[i] = y + at, m.n_out[i] = n_out[i];
            native_mmvq_many(8, m, 3072, nullptr);
        });
        run("ESIMD Q8_0, one matrix", total, [&](float* y) { native_mmvq(8, w.p, xq.p, y, 3072, total, 1, nullptr); });
    }
    for (const auto& [in, out] : std::vector<std::pair<int, int>>{{512, 2560}, {1536, 4096}, {2048, 512}, {2560, 6144}, {2560, 508}, {3584, 2560}, {4096, 4096}, {6144, 2560}, {12288, 1028}}) {
        Dv<B80> w(q80(rnd(size_t(in) * out, 0.02f)));
        Dv<float> x(rnd(in));
        Dv<uint8_t> xq(in / 32 * 36);
        native_quantize_q8_1(x.p, xq.p, in, 1, nullptr);
        run(("ESIMD Q8_0, " + std::to_string(in) + " inputs").c_str(), out, [&, in = in, out = out](float* y) { native_mmvq(8, w.p, xq.p, y, in, out, 1, nullptr); });
        for (int c : {2, 3, 4}) {   // a window's columns: each the bits of its own product
            Dv<float> xc(rnd(size_t(in) * c)), a(size_t(out) * c), b(size_t(out) * c);
            Dv<uint8_t> qc(size_t(in) / 32 * 36 * c);
            native_quantize_q8_1(xc.p, qc.p, in, c, nullptr);
            {   // the matrix's rows as three matrices in a launch
                const int o[3] = {out / 8 * 4, 4, out - out / 8 * 4 - 4};
                Dv<float> ym(size_t(out) * c), yo(size_t(out) * c);
                const void* ws[3];
                float *y1[3], *y2[3];
                for (int m = 0, at = 0; m < 3; at += o[m++]) ws[m] = w.p + size_t(at) * (in / 32), y1[m] = ym.p + size_t(at) * c, y2[m] = yo.p + size_t(at) * c;
                const bool took = native_mmvq_same_x(8, ws, qc.p, y1, o, 3, in, nullptr, c);
                for (int m = 0; m < 3; ++m) native_mmvq(8, ws[m], qc.p, y2[m], in, o[m], c, nullptr);
                const auto h1 = ym.host(), h2 = yo.host();
                same(("  three matrices in a launch, " + std::to_string(c) + " columns").c_str(), took && std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0);
            }
            native_mmvq(8, w.p, qc.p, a.p, in, out, c, nullptr);
            for (int j = 0; j < c; ++j) native_mmvq(8, w.p, qc.p + size_t(in) / 32 * 36 * j, b.p + size_t(out) * j, in, out, 1, nullptr);
            const auto ha = a.host(), hb = b.host();
            same(("  the same, " + std::to_string(c) + " columns").c_str(), std::memcmp(ha.data(), hb.data(), ha.size() * 4) == 0);
        }
    }
    struct K { int ty, in, out; size_t bytes, half[2]; };   // where the blocks' scales are
    for (const K& k : {K{10, 2560, 1536, 84, {80, 82}}, K{11, 6144, 640, 110, {108, 108}}, K{11, 512, 2560, 110, {108, 108}}, K{14, 2560, 1024, 210, {208, 208}},
                       K{14, 2048, 4096, 210, {208, 208}}, K{14, 2048, 32, 210, {208, 208}}, K{14, 4096, 2048, 210, {208, 208}}, K{14, 512, 2048, 210, {208, 208}},
                       K{13, 2048, 512, 176, {0, 2}}, K{13, 512, 2048, 176, {0, 2}}}) {
        const int n = 6;
        const size_t mat = size_t(k.in) / 256 * k.out * k.bytes, step = (mat + 255) / 256 * 256;
        std::vector<uint8_t> code(step * n);
        for (auto& c : code) c = uint8_t(rng());
        for (int m = 0; m < n; ++m)
            for (size_t at = 0; at < mat; at += k.bytes)
                for (size_t h : k.half) { const uint16_t v = uint16_t(0x1000 + rng() % 0x1000); std::memcpy(&code[step * m + at + h], &v, 2); }
        Dv<uint8_t> w(code), xq(size_t(n) * k.in / 32 * 36);
        Dv<float> x(rnd(size_t(n) * k.in));
        native_quantize_q8_1(x.p, xq.p, k.in, n, nullptr);
        run(("ESIMD type " + std::to_string(k.ty) + ", " + std::to_string(k.in) + " inputs").c_str(), k.out, [&](float* y) { native_mmvq(k.ty, w.p, xq.p, y, k.in, k.out, 1, nullptr); });
        if (k.ty != 13) for (int c : {2, 3, 4}) {   // a window's columns: each the bits of its own product
            Dv<float> a(size_t(k.out) * c), b(size_t(k.out) * c);
            native_mmvq(k.ty, w.p, xq.p, a.p, k.in, k.out, c, nullptr);
            for (int j = 0; j < c; ++j) native_mmvq(k.ty, w.p, xq.p + size_t(k.in) / 32 * 36 * j, b.p + size_t(k.out) * j, k.in, k.out, 1, nullptr);
            const auto ha = a.host(), hb = b.host();
            same(("  the same, " + std::to_string(c) + " columns").c_str(), std::memcmp(ha.data(), hb.data(), ha.size() * 4) == 0);
        }
        {   // matrices of other heights and one input in a launch: the bits of each alone, and nothing past their ends
            const int o[4] = {k.out, 32, k.out / 2, 4}, gap = 16;
            const void* ws[4];
            float *ya[4], *yb[4];
            size_t all = 0;
            for (int m = 0; m < 4; ++m) all += size_t(o[m] + gap);
            Dv<float> a(std::vector<float>(all, 7.0f)), b(std::vector<float>(all, 7.0f));
            size_t at = 0;
            for (int m = 0; m < 4; at += size_t(o[m++] + gap)) ws[m] = w.p + step * m, ya[m] = a.p + at, yb[m] = b.p + at;
            if (k.ty != 13) for (int c : {2, 3, 4}) {   // and a window's columns
                Dv<float> ac(std::vector<float>(all * c, 7.0f)), bc(std::vector<float>(all * c, 7.0f));
                float *yc[4], *yd[4];
                size_t to = 0;
                for (int m = 0; m < 4; to += size_t(o[m++] + gap) * c) yc[m] = ac.p + to, yd[m] = bc.p + to;
                const bool t = native_mmvq_same_x(k.ty, ws, xq.p, yc, o, 4, k.in, nullptr, c);
                for (int m = 0; m < 4; ++m) native_mmvq(k.ty, ws[m], xq.p, yd[m], k.in, o[m], c, nullptr);
                const auto hc = ac.host(), hd = bc.host();
                same(("  four matrices in a launch, " + std::to_string(c) + " columns").c_str(), t && std::memcmp(hc.data(), hd.data(), hc.size() * 4) == 0);
            }
            const bool took = native_mmvq_same_x(k.ty, ws, xq.p, ya, o, 4, k.in, nullptr);
            for (int m = 0; m < 4; ++m) native_mmvq(k.ty, ws[m], xq.p, yb[m], k.in, o[m], 1, nullptr);
            const auto ha = a.host(), hb = b.host();
            same("  four matrices in a launch", took && std::memcmp(ha.data(), hb.data(), ha.size() * 4) == 0);
        }
        std::vector<const void*> tab;
        for (int m = 0; m < n; ++m) tab.push_back(w.p + step * m);
        Dv<const void*> dt(tab);
        Dv<int32_t> di(std::vector<int32_t>{4, 0, 5, 1, 3, 2});
        run("  the same by ids", size_t(n) * k.out, [&](float* y) {
            MmvqIds i{};
            i.table = dt.p, i.ids = di.p, i.x = xq.p, i.x_stride = size_t(k.in) / 32 * 36, i.x_every = 1, i.y = y, i.y_stride = size_t(k.out);
            native_mmvq_ids(k.ty, i, n, k.in, k.out, nullptr);
        });
    }
    for (const auto& [in, out] : std::vector<std::pair<int, int>>{{768, 4096}, {4096, 768}}) {
        const int n = 10;
        std::vector<uint8_t> code(size_t(n) * in * out / 32 * 17);
        for (size_t i = 0; i < code.size(); ++i) code[i] = i % 17 ? uint8_t(rng()) : uint8_t(118 + rng() % 8);
        code[0] = 0, code[17] = 1;   // the smallest scales
        Dv<uint8_t> w(code), xq(size_t(n) * in / 32 * 36);
        Dv<float> x(rnd(size_t(n) * in));
        native_quantize_q8_1(x.p, xq.p, in, n, nullptr);
        run(in == 768 ? "ESIMD MXFP4, experts' up" : "ESIMD MXFP4, experts' down", size_t(n) * out, [&](float* y) {
            MmvqSlots m{};
            for (int i = 0; i < n; ++i)
                m.w[i] = w.p + size_t(i) * in * out / 32 * 17, m.x[i] = xq.p + size_t(i) * in / 32 * 36, m.y[i] = y + size_t(i) * out;
            native_mmvq_slots(39, m, n, in, out, nullptr);
        });
    }
}
}  // namespace

int main() {
    std::printf("device: %s\n", Q().get_device().get_info<sycl::info::device::name>().c_str());
    streams3();
    gdp();
    decode_moe();
    attention();
    experts();
    xe2_bits();
    std::printf("nemochonk_test: %d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
