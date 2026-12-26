// src/poly/nemochonk.cpp - Mistral 5 Nano (NemoChonk 95B-A7B) on strata-poly.
#include "nemochonk.hpp"

#include "cpu_experts.hpp"
#include "mmq.hpp"
#include "nemochonk_kernels.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if !defined(STRATA_GPU_METAL)
#include <cuda_runtime.h>
#endif

namespace strata::poly {

namespace {
constexpr float kMinWeightSum = 6.103515625e-5f;

// ---------------------------------------------------------------- optional phase timing (STRATA_NEMO_PROFILE)
// 0: off; 1: sync the stream at each phase boundary for clean device phase times; 2: host-side times only.
struct NemoProfile {
    int mode = 0;
    double acc[32] = {};
    int frames = 0;
    NemoProfile() {
        const char* v = std::getenv("STRATA_NEMO_PROFILE");
        if (v && *v) mode = std::atoi(v);
    }
};
NemoProfile& nprof() {
    static NemoProfile p;
    return p;
}
const char* const kNemoProfNames[32] = {
    "pre_norm", "mixer", "ffn_pre", "ffn", "post", "gdp_proj", "gdp_conv", "gdp_recur", "gdp_wo",
    "attn_proj", "attn_idx", "attn_core", "attn_wo", "moe_router", "moe_shared", "moe_experts",
    "moe_out", "dense_ffn", "output", "cpu_host", "event_wait", "gpu_launch", "layer_host", "moe_host",
    "prompt_copy", "route_host", "layer_total", "prompt_route_host",
};
inline double nemo_now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}
void nemo_prof_add(int idx, double ms) {
    nprof().acc[idx] += ms;
}
void nemo_prof_frame(int n) {
    NemoProfile& p = nprof();
    if (p.mode == 0) return;
    ++p.frames;
    if (p.frames < 16) return;
    std::fprintf(stderr, "nemo prof%s n=%d frames=%d:", p.mode == 1 ? "[sync]" : "[host]", n, p.frames);
    for (int i = 0; i < 28; ++i) {
        if (p.acc[i] > 0.0) std::fprintf(stderr, " %s=%.2f", kNemoProfNames[i], p.acc[i] / p.frames);
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    std::memset(p.acc, 0, sizeof(p.acc));
    p.frames = 0;
}
constexpr uint32_t kTypeQ8_0 = 8;
constexpr int kHc = 3;

/// Matrices of these types read the float activation directly: a Q8_1-only activation helper's output must be
/// written back to the float buffer before their lin() call.
bool float_matrix(uint32_t type) { return type == kTypeF32 || type == kTypeBF16; }

/// One launch for several Q8_0 projections sharing one already-quantized input (native_mmvq_many): the same bits
/// as the separate lin() calls, when every matrix is plain Q8_0 of the same input width.
struct DecodeMat {
    const Dev* w;
    float* y;
};
bool decode_q8_many(int n_in, const DecodeMat* mats, int count, const void* xq, void* stream) {
    if (count < 1 || count > 8 || !xq) return false;
    kernels::NativeMmvqMany m{};
    m.count = count;
    for (int i = 0; i < count; ++i) {
        const Dev* w = mats[i].w;
        if (!w || !w->p || w->type != kTypeQ8_0 || w->scale != 1.0f || w->n_in != n_in || w->n_out <= 0 || !mats[i].y)
            return false;
        m.w[i] = w->p;
        m.x_q8_1[i] = xq;
        m.y[i] = mats[i].y;
        m.n_out[i] = w->n_out;
    }
    if (!kernels::native_mmvq_many_fits((int) kTypeQ8_0, m, n_in)) return false;
    kernels::native_mmvq_many((int) kTypeQ8_0, m, n_in, stream);
    return true;
}

const MetaValue* need_meta(const Shards& g, const char* key) {
    const MetaValue* v = g.get(key);
    if (!v) throw std::runtime_error(std::string("nemochonk: GGUF has no ") + key);
    return v;
}

int64_t arr_at(const MetaValue* v, int il, const char* what) {
    if (!v) throw std::runtime_error(std::string("nemochonk: no ") + what);
    if (v->type == MetaType::ARRAY) {
        if ((size_t) il >= v->items.size())
            throw std::runtime_error(std::string("nemochonk: ") + what + " ends before layer " + std::to_string(il));
        return (int64_t) v->items[(size_t) il].u;
    }
    return (int64_t) v->u;
}

// STRATA_SYCL_NEMO_CROSS=0: on two cards, a layer's experts stay on the card that runs the layer.
bool cross_on() {
#if defined(STRATA_GPU_SYCL)
    const char* v = std::getenv("STRATA_SYCL_NEMO_CROSS");
    return !(v && v[0] == '0');
#else
    return false;
#endif
}

// STRATA_SYCL_NEMO_PREROUTE=0: a prompt batch's router and latent input wait for the mixer again.
bool pre_route_on() {
#if defined(STRATA_GPU_SYCL)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_NEMO_PREROUTE");
        return !(v && v[0] == '0');
    }();
    return on;
#else
    return false;
#endif
}
}  // namespace

// ---------------------------------------------------------------- geometry / loading

/// Room for a prompt chunk's activations, as i8_quantize_q8() writes them.
static size_t prompt_xq_bytes(size_t rows, int cols) {
#if defined(STRATA_GPU_SYCL)
    return Mmq::q8_bytes((int64_t) rows, cols);
#else
    return rows * (size_t) cols * 5 / 4 + 256;
#endif
}

void Nemochonk::load_geometry() {
    check_tu_abi("nemochonk");
#if defined(STRATA_GPU_METAL)
    throw std::runtime_error("nemochonk is built for CUDA, HIP and SYCL in this version");
#else
    load_shape();

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("nemochonk: unsupported model: ") + what);
    };
    const MetaValue* rbs = meta_in(*gg_, "router_bias_space");
    need(rbs && rbs->type == MetaType::STRING && (rbs->s == "score" || rbs->s == "logit"),
         "router_bias_space is not score or logit");
    router_bias_on_logits_ = rbs->s == "logit";
    need(!router_bias_on_logits_, "router_bias_space=logit is not supported yet");
    need(shape_i("hyper_connection.count") == kHc, "hyper_connection.count is not 3");
    need(shape_i("expert_gating_func") == 2, "the expert gate is not sigmoid");
    need(shape_i("expert_shared_count") == 1, "expert_shared_count is not 1");
    need(shape_i("moe_latent_size") > 0 && shape_i("moe_latent_size") % 32 == 0, "bad moe_latent_size");
    latent_ = shape_i("moe_latent_size");
    w_scale_ = shape_f("expert_weights_scale");
    w_norm_ = shape_i("expert_weights_norm") != 0;
    const MetaValue* ff = meta_in(*gg_, "feed_forward_length");
    const MetaValue* kv = meta_in(*gg_, "attention.head_count_kv");
    const MetaValue* ef = meta_in(*gg_, "expert_feed_forward_length");
    need(ff && kv && ef, "missing per-layer geometry arrays");
    n_ff_ = 0;
    n_ff_expert_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const int64_t dff = arr_at(ff, il, "feed_forward_length");
        const int64_t eff = arr_at(ef, il, "expert_feed_forward_length");
        n_ff_ = std::max(n_ff_, (int) dff);
        if (eff > 0) {
            if (n_ff_expert_ != 0 && n_ff_expert_ != (int) eff)
                need(false, "layers use different expert_feed_forward_length values");
            n_ff_expert_ = (int) eff;
        }
    }
    n_ff_exp_ = n_ff_expert_;
    int n_dense = 0, n_moe = 0;
    for (int il = 0; il < n_layer_; ++il) {
        if (arr_at(ef, il, "expert_feed_forward_length") > 0) ++n_moe;
        else if (arr_at(ff, il, "feed_forward_length") > 0) ++n_dense;
    }
    if (const MetaValue* se = meta_in(*gg_, "expert_shared_feed_forward_length"))
        n_ff_shexp_ = (int) (se->type == MetaType::ARRAY ? se->items[0].u : se->u);
    else
        n_ff_shexp_ = n_ff_exp_;
    need((n_dense == 0 || n_ff_ > 0) && (n_moe == 0 || (n_ff_expert_ > 0 && n_ff_shexp_ > 0)),
         "bad FFN widths");

    n_head_attn_ = shape_i("attention.head_count");
    n_kv_attn_ = 1;
    head_dim_ = shape_i("attention.key_length");
    need(shape_i("attention.value_length") == head_dim_, "value and key widths differ");
    need(n_head_attn_ > 0 && head_dim_ > 0 && head_dim_ % 32 == 0 && head_dim_ <= 256, "bad attention geometry");
    idx_heads_ = shape_i("attention.indexer.head_count");
    idx_dim_ = shape_i("attention.indexer.key_length");
    idx_top_k_ = shape_i("attention.indexer.top_k");
    idx_norm_eps_ = shape_f("attention.layer_norm_epsilon");
    need(idx_heads_ > 0 && idx_heads_ <= 32 && idx_dim_ == 128 && idx_top_k_ > 0,
         "bad indexer geometry (needs 128-value keys and up to 32 heads)");

    gdp_heads_ = shape_i("ssm.group_count");
    gdp_dim_ = shape_i("ssm.state_size");
    const int time_rank = shape_i("ssm.time_step_rank");
    const int inner = shape_i("ssm.inner_size");
    need(gdp_heads_ > 0 && time_rank == gdp_heads_ && inner % gdp_heads_ == 0, "bad GDP geometry");
    gdp_v_dim_ = inner / gdp_heads_;
    gdp_r_ = 3;
    need(gdp_dim_ % 32 == 0 && gdp_dim_ <= 256 && gdp_v_dim_ > 0 && gdp_v_dim_ % 32 == 0, "bad GDP dims");
    need(gdp_dim_ == 32 || gdp_dim_ == 64 || gdp_dim_ == 128 || gdp_dim_ == 256, "GDP state_size is not 32/64/128/256");
    need(n_used_ <= 32, "expert_used_count over 32 is not supported");
    need(shape_i("ssm.conv_kernel") == 4, "ssm.conv_kernel is not 4");
    gdp_channels_ = gdp_heads_ * (gdp_dim_ + gdp_r_ * (gdp_dim_ + gdp_v_dim_));
    need(shape_i("ssm.conv_kernel") == 4 && gdp_channels_ > 0, "bad GDP conv geometry");

    mixer_of_.assign((size_t) n_layer_, Mixer::kNone);
    ffn_of_.assign((size_t) n_layer_, Ffn::kNone);
    n_gdp_ = n_attn_ = 0;
    n_moe_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const int64_t k = arr_at(kv, il, "attention.head_count_kv");
        need(k == 0 || k == 1, "attention.head_count_kv is neither 0 (GDP) nor 1 (attention)");
        mixer_of_[(size_t) il] = k == 0 ? Mixer::kGdp : Mixer::kAttn;
        if (k == 0) ++n_gdp_;
        else ++n_attn_;
        const int64_t dff = arr_at(ff, il, "feed_forward_length");
        const int64_t eff = arr_at(ef, il, "expert_feed_forward_length");
        if (eff > 0) {
            ffn_of_[(size_t) il] = Ffn::kMoe;
            ++n_moe_;
        } else if (dff > 0) {
            ffn_of_[(size_t) il] = Ffn::kDense;
        } else {
            ffn_of_[(size_t) il] = Ffn::kNone;
        }
    }
    need(n_gdp_ > 0, "no GDP layers");
    need(n_layer_ == (int) mixer_of_.size(), "bad layer count");
    if (draft_) {
        mixer_of_.push_back(Mixer::kAttn);
        ffn_of_.push_back(Ffn::kMoe);
        ++n_attn_;
        ++n_moe_;
    }
    has_attn_ = n_attn_ > 0;

    const size_t gdp_conv_floats = (size_t) 3 * (size_t) gdp_channels_;
    const size_t gdp_state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
    rec_n_calc_ = (size_t) n_gdp_ * (gdp_conv_floats + gdp_state_floats);

    // Parallel slots: each sequence has its own state and KV/index caches (Engine binds them a row at a time).
    if (opt_.kv_resident > 0) throw std::runtime_error("nemochonk: --kv-resident is not supported yet");
#endif
}

size_t Nemochonk::recurrent_floats() const {
    const size_t gdp_conv_floats = (size_t) 3 * (size_t) gdp_channels_;
    const size_t gdp_state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
    size_t card_gdp = 0;
    for (int il = 0; il < n_layer_; ++il) {
        if (runs(il) && mixer_of_[(size_t) il] == Mixer::kGdp) ++card_gdp;
    }
    return card_gdp * (gdp_conv_floats + gdp_state_floats);
}

void Nemochonk::begin_pass() { blocks_.assign(layers_.size(), Block{}); }

void Nemochonk::load_layer(int il) {
#if defined(STRATA_GPU_METAL)
    (void) il;
#else
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    B.mixer = mixer_of_[(size_t) il];
    B.ffn = ffn_of_[(size_t) il];
    const bool is_draft = (il == n_layer_);

    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) {
        return upload(tensor(il, n), blk(il, n), a, b, kF32);
    };
    auto mat = [&](const char* n, int64_t a, int64_t b) {
        return upload(tensor(il, n), blk(il, n), a, b, kAnyMat);
    };

    if (!next_ && !hc_head_read_.p)
        hc_head_read_ = upload(gg_->find("hc_head_read.weight"), "hc_head_read.weight", kHc, 1, kF32);
    L.attn_norm = f32("attn_norm.weight", n_embd_);
    if (!is_draft) {
        B.hc_attn_read = f32("hc_attn_read.weight", kHc, 1);
        B.hc_attn_write = f32("hc_attn_write.weight", kHc, 1);
        B.hc_attn_mix = f32("hc_attn_mix.weight", kHc, kHc);
    }
    if (B.ffn != Ffn::kNone) {
        L.ffn_norm = f32("ffn_norm.weight", n_embd_);
        if (!is_draft) {
            B.hc_ffn_read = f32("hc_ffn_read.weight", kHc, 1);
            B.hc_ffn_write = f32("hc_ffn_write.weight", kHc, 1);
            B.hc_ffn_mix = f32("hc_ffn_mix.weight", kHc, kHc);
        }
    }

    if (B.mixer == Mixer::kGdp) {
        const int64_t hd = (int64_t) gdp_heads_ * gdp_dim_;
        const int64_t hv = (int64_t) gdp_heads_ * gdp_v_dim_;
        const int64_t rd = hd * gdp_r_, rv = hv * gdp_r_;
        B.wq = mat("attn_q.weight", n_embd_, hd);
        B.wk = mat("attn_k.weight", n_embd_, rd);
        B.wv = mat("attn_v.weight", n_embd_, rv);
        B.wg = mat("attn_gate.weight", n_embd_, hv);
        B.wo = mat("attn_output.weight", hv, n_embd_);
        B.conv1d = f32("ssm_conv1d.weight", 4, gdp_channels_);
        B.alpha = mat("ssm_alpha.weight", n_embd_, gdp_heads_);
        B.beta = mat("ssm_beta.weight", n_embd_, (int64_t) gdp_heads_ * gdp_r_);
        B.ssm_a = f32("ssm_a.weight", gdp_heads_, 1);
        B.ssm_dt = f32("ssm_dt.bias", gdp_heads_, 1);
        B.ssm_norm = f32("ssm_norm.weight", hv, 1);
    } else if (B.mixer == Mixer::kAttn) {
        B.wq_a = mat("attn_q.weight", n_embd_, (int64_t) n_head_attn_ * head_dim_);
        B.wk_a = mat("attn_k.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wv_a = mat("attn_v.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wo_a = mat("attn_output.weight", (int64_t) n_head_attn_ * head_dim_, n_embd_);
        B.idx_k = mat("indexer.attn_k.weight", n_embd_, idx_dim_);
        B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_, 1);
        B.idx_k_norm_b = f32("indexer.k_norm.bias", idx_dim_, 1);
        B.idx_q_b = mat("indexer.attn_q_b.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
        B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
        B.idx_q_norm = f32("indexer.q_norm.weight", n_embd_, 1);
        B.idx_q_norm_b = f32("indexer.q_norm.bias", n_embd_, 1);
    }

    if (B.ffn == Ffn::kDense) {
        B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
    } else if (B.ffn == Ffn::kMoe) {
        B.ffn_pre_exp_norm = f32("ffn_pre_exp_norm.weight", n_embd_);
        if (!is_draft) B.hc_moe_read = f32("hc_moe_read.weight", kHc, 1);
        B.routed_norm = f32("ffn_routed_norm.weight", latent_, 1);
        B.latent_down = mat("ffn_latent_down.weight", n_embd_, latent_);
        B.latent_up = mat("ffn_latent_up.weight", latent_, n_embd_);
        if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
            if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
                throw std::runtime_error(blk(il, "exp_probs_b.bias") + " is " + shape_of(*b) +
                                         ", expected F32 [" + std::to_string(n_expert_) + "]");
            home(*b).payload(*b);
            B.probs_b.resize((size_t) n_expert_);
            std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
        } else {
            B.probs_b.assign((size_t) n_expert_, 0.f);
        }
        L.exp_embd = latent_;
        L.ungated = true;
        L.sqrelu = true;
        load_moe(il, true);
    }
#endif
}

void Nemochonk::on_loaded() {
    // The whole layer has already run inside layer_head(); the base MoE dispatcher must not run a second time.
    for (Layer& L : layers_) L.moe = false;
    if (split_root_ && !next_) const_cast<Nemochonk*>(static_cast<const Nemochonk*>(split_root_))->cross_experts();
}

int Nemochonk::widest() const {
    return std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, n_head_attn_ * head_dim_, latent_});
}

// ---------------------------------------------------------------- caches / state

void Nemochonk::alloc_caches() {
#if defined(STRATA_GPU_METAL)
    throw std::runtime_error("nemochonk is built for CUDA, HIP and SYCL in this version");
#else
    // GDP state slices in state_ (base allocates and zeroes state_ before calling alloc_caches()).
    size_t off = 0;
    for (size_t il = 0; il < blocks_.size(); ++il) {
        Block& B = blocks_[il];
        if (!runs((int) il) || mixer_of_[il] != Mixer::kGdp) continue;
        const size_t conv_floats = (size_t) 3 * (size_t) gdp_channels_;
        const size_t state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
        B.state_off = off;
        B.state_len = conv_floats + state_floats;
        B.conv_state = state_ + off;
        off += conv_floats;
        B.gdp_state = state_ + off;
        off += state_floats;
    }
    if (off != recurrent_floats()) throw std::logic_error("nemochonk: state offsets disagree with recurrent_floats()");

    if (has_attn_) {
        if (basinkv_on()) {
            int basin_idx = 0;
            for (size_t il = 0; il < blocks_.size(); ++il) {
                Block& B = blocks_[il];
                if (runs((int) il) && B.mixer == Mixer::kAttn) B.basin_layer = basin_idx++;
            }
            if (basin_idx > 0 && basinkvs_.empty()) {
                BasinKvConfig cfg;
                cfg.n_layers = basin_idx;
                cfg.n_head_q = n_head_attn_;
                cfg.n_head_kv = n_kv_attn_;
                cfg.head_dim = head_dim_;
                cfg.rope_dim = 0;   // NemoChonk has no RoPE
                cfg.block_size = 16;
                basinkv_partition_window(opt_.basinkv_resident, cfg.block_size, cfg.sink_blocks, cfg.sparse_blocks,
                                         cfg.local_blocks);
                cfg.max_seq_len = opt_.max_context;
                cfg.transfer_cap = opt_.basinkv_cap;
                cfg.quest_alpha = opt_.basinkv_alpha;
                cfg.sphere_beta = opt_.basinkv_beta;
                cfg.index_mode = basinkv_parse_index_mode(opt_.basinkv_index);
                cfg.host_quant = basinkv_parse_host_quant(opt_.basinkv_kv_quant);
                cfg.hot_quant = BasinHotQuant::kF16;
                cfg.external_scores = false;
                cfg.summary_first_layer = 0;
                cfg.device_id = device_;
                const int n_seqs = std::max(1, opt_.batch + 1);
                if (opt_.basinkv_pool_mib != 0)
                    basin_store_ = BasinKvBlockStore::create(cfg, n_seqs, opt_.basinkv_pool_mib);
                basinkvs_.resize((size_t) n_seqs);
                for (int s = 0; s < n_seqs; ++s) {
                    basinkvs_[(size_t) s] = std::make_unique<BasinKvPool>();
                    if (basin_store_) basinkvs_[(size_t) s]->init(cfg, basin_store_);
                    else basinkvs_[(size_t) s]->init(cfg);
                    basinkvs_[(size_t) s]->set_seq_tag(s);
                }
                const size_t stage_elems = (size_t) basin_stage_rows_ * (size_t) n_kv_attn_ * (size_t) head_dim_;
                basin_stage_k_ = (uint16_t*) dmalloc(stage_elems * sizeof(uint16_t), "nemochonk basin stage k");
                basin_stage_v_ = (uint16_t*) dmalloc(stage_elems * sizeof(uint16_t), "nemochonk basin stage v");
                const BasinKvFootprint fp = basinkvs_[0]->footprint();
                const double mib = 1.0 / double(1024 * 1024);
                std::fprintf(stderr,
                             "strata-poly: Nemochonk BasinKV: %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                             "cap=%d, index=%s, host=%s, UVA=%s | %.1f MiB VRAM, %.1f MiB host\n",
                             basin_idx, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                             cfg.block_size, cfg.transfer_cap, opt_.basinkv_index.c_str(), opt_.basinkv_kv_quant.c_str(),
                             basinkvs_[0]->is_using_uva() ? "yes" : "no",
                             (double) fp.gpu_total_bytes * mib, (double) fp.host_pinned_bytes * mib);
            }
        } else {
            const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
            const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
            for (size_t il = 0; il < blocks_.size(); ++il) {
                if (!runs((int) il) || mixer_of_[il] != Mixer::kAttn) continue;
                Block& B = blocks_[il];
                B.k_cache = (uint16_t*) kv_alloc(kv_row, 1);
                B.v_cache = (uint16_t*) kv_alloc(kv_row, 1);
                B.idx_keys = (uint16_t*) kv_alloc(idx_row, 1);
            }
        }
    }
    if (!moe_ev_)
        ck(cudaEventCreateWithFlags((cudaEvent_t*) &moe_ev_, cudaEventDisableTiming), "nemochonk event");
    if (!h_dec_log_ && n_expert_ > 0) {
        h_dec_log_ = (float*) hmalloc(((size_t) n_expert_ + (size_t) latent_) * sizeof(float), "nemochonk router");
        h_dec_lat_ = h_dec_log_ + n_expert_;
        h_dec_cpu_ = (float*) hmalloc((size_t) latent_ * sizeof(float), "nemochonk cpu latent");
    }
    if (!h_prompt_in_ && latent_ > 0) {
        const size_t max_rows = (size_t) std::max(rows_, opt_.prompt_batch);
        if (max_rows == 0) throw std::logic_error("nemochonk: no prompt rows");
        gqa_max_prompt_rows_ = max_rows;
        h_prompt_in_ = (float*) hmalloc(max_rows * (size_t) latent_ * sizeof(float), "nemochonk prompt input");
        h_prompt_out_ = (float*) hmalloc(max_rows * (size_t) latent_ * sizeof(float), "nemochonk prompt output");
        if (pre_route_on() && n_expert_ > 0)
            h_prompt_log_ = (float*) hmalloc(max_rows * (size_t) n_expert_ * sizeof(float), "nemochonk prompt router");
    }
    if (!gqa_inited_) {
        gqa_inited_ = true;
        bool any_gqa = false;
        for (const Layer& L : layers_) {
            kernels::gemm_iq_i8_allow((int) L.gu_type, true);
            kernels::gemm_iq_i8_allow((int) L.d_type, true);
            if (gqa_layer_ok(L)) any_gqa = true;
        }
        const char* pgpu = std::getenv("STRATA_NEMO_PROMPT_GPU");
        gqa_on_ = any_gqa && !(pgpu && pgpu[0] == '0');
        if (gqa_on_ && latent_ > 0 && n_ff_expert_ > 0) {
            const size_t chunk = (size_t) kGpuRouteChunk;
            gqa_xq_in_ = dmalloc(prompt_xq_bytes(chunk, latent_), "nemochonk prompt xq in");
            gqa_xq_hid_ = dmalloc(prompt_xq_bytes(chunk, n_ff_expert_), "nemochonk prompt xq hid");
            gqa_hid_ = (float*) dmalloc(chunk * (size_t) n_ff_expert_ * sizeof(float), "nemochonk prompt hid");
            gqa_delta_ = (float*) dmalloc(chunk * (size_t) latent_ * sizeof(float), "nemochonk prompt delta");
            gqa_cpu_dev_ =
                (float*) dmalloc(gqa_max_prompt_rows_ * (size_t) latent_ * sizeof(float), "nemochonk prompt cpu latent");
            auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
            size_t o = 0;
            gqa_off_bounds_ = o;
            o = al(o + (size_t) (n_expert_ + 1) * sizeof(int32_t));
            gqa_off_at_up_ = o;
            o = al(o + (size_t) n_expert_ * sizeof(int64_t));
            gqa_off_at_down_ = o;
            o = al(o + (size_t) n_expert_ * sizeof(int64_t));
            gqa_off_tok_ = o;
            o = al(o + chunk * sizeof(int32_t));
            gqa_off_w_ = o;
            o = al(o + chunk * sizeof(float));
            gqa_off_tok_off_ = o;
            o = al(o + (gqa_max_prompt_rows_ + 1) * sizeof(int32_t));
            gqa_off_pos_idx_ = o;
            o = al(o + chunk * sizeof(int32_t));
            gqa_off_pos_w_ = o;
            o = al(o + chunk * sizeof(float));
            gqa_desc_chunk_bytes_ = o;
            gqa_max_chunks_ = (gqa_max_prompt_rows_ * (size_t) n_used_ + chunk - 1) / chunk + 4;
            if (gqa_max_chunks_ < 4) gqa_max_chunks_ = 4;
            gqa_desc_bytes_ = gqa_desc_chunk_bytes_ * gqa_max_chunks_;
            gqa_desc_ = (uint8_t*) dmalloc(gqa_desc_bytes_, "nemochonk prompt gpu descriptors");
            gqa_desc_h_ = (uint8_t*) hmalloc(gqa_desc_bytes_, "nemochonk prompt gpu descriptor staging");
            const char* sten = std::getenv("STRATA_NEMO_STREAM");
            if (sten && sten[0] == '0') stream_on_ = false;
            const char* smu = std::getenv("STRATA_NEMO_STREAM_MIN_USES");
            if (smu && *smu) stream_min_uses_ = std::atoi(smu);
            const char* smb = std::getenv("STRATA_NEMO_STAGE_MB");
            const int mb = smb && *smb ? std::atoi(smb) : 512;
            size_t stride = 0;
            for (const Layer& L : layers_) {
                if (gqa_layer_ok(L) && L.gu2() > 0) {
                    const size_t one = (L.gu2() + L.d_bytes + 255) & ~size_t(255);
                    if (one > stride) stride = one;
                }
            }
            if (stream_on_ && mb > 0 && stride > 0) {
                const size_t slots = std::min((size_t) n_expert_, ((size_t) mb << 20) / stride);
                if (slots > 0) {
                    cudaStream_t copy = nullptr;
                    try {
                        ck(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "nemochonk copy stream");
                        void* stage = dmalloc(slots * stride, "nemochonk prompt streamed expert stage");
                        gqa_slot_stride_ = stride;
                        gqa_stage_slots_ = slots;
                        gqa_stage_ = stage;
                        gqa_copy_st_ = (void*) copy;
                        stage_slot_exp_.assign(slots, -1);
                        stage_slot_epoch_.assign(slots, -1);
                    } catch (const std::exception& e) {
                        if (copy) (void) cudaStreamDestroy(copy);
                        gqa_stage_ = nullptr;
                        gqa_stage_slots_ = 0;
                        gqa_slot_stride_ = 0;
                        std::fprintf(stderr, "strata-poly: nemochonk prompt streaming disabled: %s\n", e.what());
                    }
                }
            }
        }
    }
    caches_ready_ = true;
#endif
}

Nemochonk::~Nemochonk() {
#if !defined(STRATA_GPU_METAL)
    if (moe_ev_) cudaEventDestroy((cudaEvent_t) moe_ev_);
    if (h_dec_log_) hfree(h_dec_log_);
    if (h_dec_cpu_) hfree(h_dec_cpu_);
    if (h_prompt_in_) hfree(h_prompt_in_);
    if (h_prompt_log_) hfree(h_prompt_log_);
    if (h_prompt_out_) hfree(h_prompt_out_);
    if (gqa_desc_h_) hfree(gqa_desc_h_);
    if (gqa_copy_st_) cudaStreamDestroy(cs(gqa_copy_st_));
    if (h_cross_out_) hfree(h_cross_out_);
    if (far_head_.h_x) hfree(far_head_.h_x);
    if (far_head_.h_y) hfree(far_head_.h_y);
    if (far_head_.near) cudaFree(far_head_.near);
    if (far_head_.ev) cudaEventDestroy((cudaEvent_t) far_head_.ev);
    if (cross_card_ >= 0) {
        OnCard there(cross_card_, true);
        for (void* p : cross_mem_) cudaFree(p);
        if (cross_.st) cudaStreamDestroy(cs(cross_.st));
    }
#endif
}

void Nemochonk::assign_scratch() {
#if defined(STRATA_GPU_METAL)
#else
    const size_t n = (size_t) buf_rows_;
    const size_t e = (size_t) n_embd_;
    auto fb = [&](size_t count) { return fbuf(count); };
    shortcut_ = fb(n * e);
    if (n_gdp_ > 0) {
        const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
        gdp_q_ = fb(n * h * d);
        gdp_k_ = fb(n * r * h * d);
        gdp_v_ = fb(n * r * h * v);
        gdp_conv_ = fb(n * (size_t) gdp_channels_);
        gdp_gate_ = fb(n * h * v);
        gdp_alpha_ = fb(n * h);
        gdp_beta_ = fb(n * r * h);
        gdp_o_ = fb(n * h * v);
        gdp_out_ = fb(n * h * v);
    }
    if (has_attn_) {
        const size_t hd = (size_t) n_head_attn_ * (size_t) head_dim_;
        const size_t kvd = (size_t) n_kv_attn_ * (size_t) head_dim_;
        q_ = fb(n * hd);
        k_ = fb(n * kvd);
        v_ = fb(n * kvd);
        att_ = fb(n * hd);
        att_part_ = fb((size_t) n_head_attn_ * 32 * ((size_t) head_dim_ + 2));
        if (basinkv_on()) {
            const int res_max = std::max(opt_.basinkv_resident, basin_stage_rows_);
            basin_score_floats_ = std::max<size_t>(
                strata::poly::attend_split_floats(basin_chunk_, n_head_attn_, std::max<int>((int) n, 64), head_dim_),
                (size_t) n * (size_t) n_head_attn_ * (size_t) res_max);
            basin_score_ = fb(basin_score_floats_);
            awork_ = fb(n * hd);
            part_out_ = fb(n * hd);
            part_ml_ = fb(4 * n * (size_t) n_head_attn_);
        } else {
            idx_k_ = fb(n * (size_t) idx_dim_);
            idx_q_ = fb(n * (size_t) idx_heads_ * (size_t) idx_dim_);
            idx_w_ = fb(n * (size_t) idx_heads_);
            sel_ = (int32_t*) fb(n * (size_t) idx_top_k_);
            // Indexer scores a prompt chunk's rows at a time, and idx_select is one block a row: 16 rows left most
            // of the multiprocessors idle.  Rows are independent, so the chunk may be wider without changing a bit;
            // STRATA_NEMO_SCORE_ROWS sets it, the buffer (rows * max_context floats) stays under 128 MiB.
            size_t want_rows = 128;
            if (const char* v = std::getenv("STRATA_NEMO_SCORE_ROWS")) want_rows = (size_t) std::max(1, std::atoi(v));
            const size_t room = ((size_t) 128 << 20) / (sizeof(float) * (size_t) std::max(1, (int) opt_.max_context));
            want_rows = std::min(want_rows, std::max<size_t>(16, room));
            score_rows_ = (int) std::max<size_t>(1, std::min<size_t>(n, want_rows));
            score_ = fb((size_t) score_rows_ * (size_t) opt_.max_context);
        }
    }
    if (n_moe_ > 0) {
        latent_in_ = fb(n * (size_t) latent_);
        latent_out_ = fb(n * (size_t) latent_);
        dec_rl_lat_ = fb((size_t) n_expert_ + (size_t) latent_);
        hid_ = fb((size_t) n_ff_expert_);
        expert_out_ = fb((size_t) latent_);
        const size_t xl = (kernels::native_q8_1_bytes(latent_) + 3) / 4;
        const int widest_q8 = std::max({n_ff_expert_, n_ff_shexp_, n_ff_, n_embd_});
        const size_t xh = (kernels::native_q8_1_bytes(widest_q8) + 3) / 4;
        xq_lat_ = (void*) fb(xl);
        xq_hid_ = (void*) fb(xh);
        xq_short_ = (void*) fb((kernels::native_q8_1_bytes(n_embd_) + 3) / 4);
        dec_hid_ = fb((size_t) n_used_ * (size_t) n_ff_expert_);
        dec_out_ = fb((size_t) n_used_ * (size_t) latent_);
        dec_hid_q8_ = (void*) fb(((size_t) n_used_ * kernels::native_q8_1_bytes(n_ff_expert_) + 3) / 4);
        lat_cpu_dev_ = fb((size_t) latent_);
        // --batch and short prompt tails: the slots launches of up to 32 routes, and the CPU experts' rows
        const size_t q8l_words = (kernels::native_q8_1_bytes(latent_) * 64 + 3) / 4;
        bat_xq_lat_ = (void*) fb(q8l_words);
        bat_hid_ = fb((size_t) kernels::kMmvqSlotsMax * (size_t) n_ff_expert_);
        bat_hid_q8_ = (void*) fb(((size_t) kernels::kMmvqSlotsMax * kernels::native_q8_1_bytes(n_ff_expert_) + 3) / 4);
        bat_out_ = fb((size_t) kernels::kMmvqSlotsMax * (size_t) latent_);
        bat_cpu_dev_ = fb((size_t) std::min<size_t>(n, 64) * (size_t) latent_);
    }
#endif
}

std::string Nemochonk::row_format_tag() const {
    if (!basinkv_on()) return "nemochonk-fp16kv-gdr-v1";
    const BasinKvPool* pool = basinkv_of(0);
    const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
    const uint64_t seed = pool ? pool->config().wht_seed : BasinKvConfig{}.wht_seed;
    return "nemochonk:basinkv:v1:" + std::string(basinkv_host_quant_name(hq)) + ":seed=" + std::to_string(seed);
}

size_t Nemochonk::card_row_bytes() const {
    size_t card_attn = 0;
    for (size_t il = 0; il < mixer_of_.size(); ++il) {
        if (runs((int) il) && mixer_of_[il] == Mixer::kAttn) ++card_attn;
    }
    if (card_attn == 0) return 0;
    if (basinkv_on()) {
        const BasinKvPool* pool = basinkv_of(0);
        const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        return card_attn * basinkv_packed_row_bytes(n_kv_attn_, head_dim_, hq);
    }
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    return card_attn * (2 * kv_row + idx_row);
}

bool Nemochonk::prepare_save_rows(int64_t end) {
    if (!basinkv_on() || !basin_store_) return true;
    BasinKvPool* pool = basinkv_cur();
    if (!pool || !pool->is_paged()) return true;
    const int32_t need = pool->blocks_needed_to((int32_t) end);
    if (need <= 0) return true;
    try {
        basin_store_->reserve(need, st_);
        return true;
    } catch (const BasinKvPoolExhausted&) {
        return false;
    }
}

void Nemochonk::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    if (!has_attn_ || n == 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        const size_t layer_bytes = (size_t) n * pool->packed_row_bytes();
        for (const Block& B : blocks_) {
            if (B.basin_layer < 0) continue;
            pool->pad_zeros_to(B.basin_layer, (int32_t) (first + n), st_);
            pool->export_rows_packed(B.basin_layer, (int32_t) first, (int32_t) n, dst, st_);
            dst += layer_bytes;
        }
        return;
    }
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t kv_bytes = (size_t) n * kv_row, idx_bytes = (size_t) n * idx_row;
    for (const Block& B : blocks_) {
        if (!B.k_cache) continue;
        ck(cudaMemcpy(dst, (const uint8_t*) B.k_cache + (size_t) first * kv_row, kv_bytes, cudaMemcpyDeviceToHost),
           "save rows");
        dst += kv_bytes;
        ck(cudaMemcpy(dst, (const uint8_t*) B.v_cache + (size_t) first * kv_row, kv_bytes, cudaMemcpyDeviceToHost),
           "save rows");
        dst += kv_bytes;
        ck(cudaMemcpy(dst, (const uint8_t*) B.idx_keys + (size_t) first * idx_row, idx_bytes, cudaMemcpyDeviceToHost),
           "save rows");
        dst += idx_bytes;
    }
}

void Nemochonk::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    if (!has_attn_ || n == 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        const size_t rbytes = pool->packed_row_bytes();
        const size_t layer_all = (size_t) count * rbytes;
        const size_t skip = (size_t) (first - from) * rbytes;
        for (const Block& B : blocks_) {
            if (B.basin_layer < 0) continue;
            pool->import_rows_packed(B.basin_layer, src + skip, (int32_t) first, (int32_t) n, st_);
            src += layer_all;
        }
        return;
    }
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t kv_all = (size_t) count * kv_row, idx_all = (size_t) count * idx_row;
    const size_t kv_skip = (size_t) (first - from) * kv_row, idx_skip = (size_t) (first - from) * idx_row;
    const size_t kv_bytes = (size_t) n * kv_row, idx_bytes = (size_t) n * idx_row;
    for (Block& B : blocks_) {
        if (!B.k_cache) continue;
        ck(cudaMemcpy((uint8_t*) B.k_cache + (size_t) first * kv_row, src + kv_skip, kv_bytes, cudaMemcpyHostToDevice),
           "load rows");
        src += kv_all;
        ck(cudaMemcpy((uint8_t*) B.v_cache + (size_t) first * kv_row, src + kv_skip, kv_bytes, cudaMemcpyHostToDevice),
           "load rows");
        src += kv_all;
        ck(cudaMemcpy((uint8_t*) B.idx_keys + (size_t) first * idx_row, src + idx_skip, idx_bytes,
                      cudaMemcpyHostToDevice),
           "load rows");
        src += idx_all;
    }
}

void Nemochonk::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.state_len == 0 || !state_) return;
    ck(cudaMemcpyAsync(dst + B.state_off * sizeof(float), state_ + B.state_off, B.state_len * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "save state");
}

// ---------------------------------------------------------------- forward

// STRATA_NEMO_ROUTER_COPY=1: the router's outputs reach the host by a copy after the kernel, as before.
bool Nemochonk::router_host_write() const {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NEMO_ROUTER_COPY");
        return !(v && v[0] != '0');
    }();
    return on;
}

#if defined(STRATA_GPU_SYCL)
// A prompt batch's kernels leave their rows as the halves its products read, in mqx_ where Mmq::quantize() would write them:
// lin() made them of the floats for each matrix, and the Q8_1 rows the norms wrote were for nobody.  The shortcut's lie
// behind the mixer's.  STRATA_SYCL_NEMO_HALVES=0: as before.
size_t Nemochonk::halves_room(int n) const {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_NEMO_HALVES");
        return !(v && v[0] == '0');
    }();
    const size_t room = (Mmq::q8_bytes(n, n_embd_) + 255) / 256 * 256;
    return on && n >= kStageRows && mmq_ && mqx_ && !prompt_lent_ && !work_lent_ && quantize_once() && 2 * room <= mqx_bytes_ ? room : 0;
}
bool Nemochonk::halves_lin(const Dev& w, const float* x, float* y, int n, const void* xh) {
    if (!halves_product(w, n)) return false;
    lin_half(w, x, y, n, xh);
    return true;
}
bool Nemochonk::halves_product(const Dev& w, int n) const {
    return halves_room(n) && !float_matrix(w.type) && Mmq::fits((int) w.type, w.n_out, w.n_in) &&
           !(half_sum_guard_ && Mmq::half_sums((int) w.type)) && Mmq::q8_bytes(n, w.n_in) <= mqx_bytes_;
}
#endif

void Nemochonk::layer_head(Layer& L, int il, int n) {
    if (n <= 0) return;
    const bool prof = nprof().mode != 0;
    const bool ps = nprof().mode == 1;
    const double host_start = prof ? nemo_now_ms() : 0.0;
    double t0 = host_start;
    auto mark = [&](int slot) {
        if (!prof) return;
        if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    Block& B = blocks_[(size_t) il];
    if (n == 1 && !prof && B.mixer == Mixer::kGdp && !rows_step(n) && !basinkv_on() && snap_bits_ == 0) {
        layer_head_dec(L, B, il);
        return;
    }
    // Pre-mixer read (and the shortcut read from the same streams, while they are still pre-mixer), fused with the
    // RMS norm(s).
    xn_halves_ = 0;
    void* short_halves = nullptr;
#if defined(STRATA_GPU_SYCL)
    if (const size_t room = halves_room(n)) {
        const bool moe = B.ffn == Ffn::kMoe;
        invalidate_mqx();
        if (moe) short_halves = (uint8_t*) mqx_ + room;
        nemochonk::hc3_pre_norm_half(r_, fp(B.hc_attn_read), fp(L.attn_norm), moe ? fp(B.hc_moe_read) : nullptr,
                                     moe ? fp(B.ffn_pre_exp_norm) : nullptr, xn_, moe ? shortcut_ : nullptr, mqx_, n_embd_, n,
                                     rms_eps_, st_, short_halves);
        xn_halves_ = n;
    } else
#endif
    if (B.ffn == Ffn::kMoe)
        nemochonk::hc3_pre_norm(r_, fp(B.hc_attn_read), fp(L.attn_norm), fp(B.hc_moe_read), fp(B.ffn_pre_exp_norm),
                                xn_, shortcut_, xq_, n_embd_, n, rms_eps_, st_, n == 1 ? xq_short_ : nullptr);
    else
        nemochonk::hc3_pre_norm(r_, fp(B.hc_attn_read), fp(L.attn_norm), nullptr, nullptr, xn_, nullptr, xq_, n_embd_,
                                n, rms_eps_, st_);
    mark(0);
    if (B.ffn == Ffn::kMoe && n == 1) {
        // The router logits and latent input depend only on the pre-mixer shortcut, so queue them before the mixer
        // and let the CPU route and run the uncached experts while the card runs the mixer and shared expert.
        Layer& Lm = layers_[(size_t) il];
        bool routed_latent = false, host_written = false;
        if (Lm.gate_inp.type == 0 && Lm.gate_inp.scale == 1.0f && B.latent_down.type == kTypeQ8_0 &&
            B.latent_down.scale == 1.0f) {
            // the kernel stores the outputs in the pinned copy too: no copy engine between it and the next launch
            host_written = router_host_write();
            routed_latent = nemochonk::decode_router_latent(Lm.gate_inp.p, B.latent_down.p, shortcut_, xq_short_,
                                                            dec_rl_lat_, n_embd_, n_expert_, latent_, st_,
                                                            host_written ? h_dec_log_ : nullptr);
        }
        if (!routed_latent) {
            host_written = false;
            lin(Lm.gate_inp, shortcut_, dec_rl_lat_, 1);
            lin(B.latent_down, shortcut_, dec_rl_lat_ + n_expert_, 1, xq_short_);
        }
        if (!host_written)
            ck(cudaMemcpyAsync(h_dec_log_, dec_rl_lat_, ((size_t) n_expert_ + (size_t) latent_) * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(st_)),
               "router and latent");
        ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "moe ready");
        kernels::native_quantize_q8_1(dec_rl_lat_ + n_expert_, xq_lat_, latent_, 1, st_);
    }
    // A prompt batch's router and latent input depend on the shortcut alone too: ahead of the mixer, so that the host
    // routes while the card runs it.
    pre_routed_ = 0;
    const bool crossed = (size_t) il < crossed_.size() && crossed_[(size_t) il];
    if (h_prompt_log_ && B.ffn == Ffn::kMoe && (n >= 64 || (n > 1 && crossed)) && (size_t) n <= gqa_max_prompt_rows_ && !prof) {
#if defined(STRATA_GPU_SYCL)
        // the shortcut's product first: lin() may write mqx_ for the router's, and then the mixer's rows are made again
        if (!(short_halves && halves_lin(B.latent_down, shortcut_, latent_in_, n, short_halves))) {
            lin(B.latent_down, shortcut_, latent_in_, n);
            xn_halves_ = 0;
        }
        if (!float_matrix(L.gate_inp.type)) xn_halves_ = 0;
        lin(L.gate_inp, shortcut_, rl_, n);
#else
        lin(L.gate_inp, shortcut_, rl_, n);
        lin(B.latent_down, shortcut_, latent_in_, n);
#endif
        ck(cudaMemcpyAsync(h_prompt_log_, rl_, (size_t) n * (size_t) n_expert_ * sizeof(float), cudaMemcpyDeviceToHost,
                           cs(st_)), "router");
        ck(cudaMemcpyAsync(h_prompt_in_, latent_in_, (size_t) n * (size_t) latent_ * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "latent input");
        ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "moe ready");
        pre_routed_ = n;
    }
    if (B.mixer == Mixer::kGdp) {
        gdp_layer(B, il, n);
    } else {
        attn_layer(B, il, n, pos_);
    }
    mark(1);

    if (B.ffn == Ffn::kNone) {
        nemochonk::hc3_write(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, n_embd_, n, st_);
        if (prof) {
            nemo_prof_add(22, nemo_now_ms() - host_start);
            nemo_prof_frame(n);
        }
        return;
    }
    xn_halves_ = 0;
#if defined(STRATA_GPU_SYCL)
    if (halves_room(n)) {
        invalidate_mqx();
        nemochonk::hc3_write_ffn_norm_half(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, fp(B.hc_ffn_read), fp(L.ffn_norm),
                                           xn_, mqx_, n_embd_, n, rms_eps_, st_);
        xn_halves_ = n;
    } else
#endif
    nemochonk::hc3_write_ffn_norm(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, fp(B.hc_ffn_read), fp(L.ffn_norm),
                                  xn_, xq_, n_embd_, n, rms_eps_, st_);
    mark(2);
    decode_wrote_hc3_ = false;
    if (B.ffn == Ffn::kDense) dense_ffn(B, il, n);
    else moe_ffn(B, il, n);
    mark(3);
    if (B.ffn == Ffn::kMoe && n == 1) {
        if (!decode_wrote_hc3_)
            nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, n, st_, h_);
    } else {
        nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, n, st_);
    }
    mark(4);
    if (prof) {
        nemo_prof_add(22, nemo_now_ms() - host_start);
        nemo_prof_frame(n);
    }
}

// STRATA_NEMO_HANDOFF: how a layer split hands one token's rows from card to card (Engine::peer_handoff()).
// 0: through pinned host memory, as every family does; 1 (default): a peer copy on the card's stream, waited for by
// the next card's stream through an event; 2: the same, written by a copy kernel.
int Nemochonk::peer_handoff() const {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_NEMO_HANDOFF");
        return v && v[0] ? std::atoi(v) : 1;
    }();
    return mode;
}

// STRATA_NEMO_GRAPHS=0: the launches of layer_head_dec()'s front part are made one by one, not replayed.
// SYCL: never, a command graph has no event that the host can wait for before the whole graph has run.
bool Nemochonk::dec_graphs() const {
#if defined(STRATA_GPU_SYCL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NEMO_GRAPHS");
        return !(v && v[0] == '0');
    }();
    return on && part_graphs(1);
#endif
}

#if defined(STRATA_GPU_SYCL)
// STRATA_SYCL_NEMO_FUSED=0: a decoded token's convolution and norms, recurrence and gate, router and latent rounding are
// launches of their own again.
static bool fused_dec() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_NEMO_FUSED");
        return !(v && v[0] == '0');
    }();
    return on;
}
#endif

// One token through a recurrent (GDP) layer.  Its launches up to the router's host work (the mixer, the shared expert,
// the router and latent kernel with its pinned copy) are the same for every token: they are recorded once, a graph a
// layer, and replayed with one call.  Then this thread routes and launches the experts, which depend on the router's
// answer (a layer without routed experts has nothing after its front part).  Same launches, same order as
// layer_head() makes for them one by one.
void Nemochonk::layer_head_dec(Layer& L, Block& B, int il) {
    constexpr int n = 1;
    const bool moe = B.ffn == Ffn::kMoe;
    const auto front = [&] {
        if (moe)
            nemochonk::hc3_pre_norm(r_, fp(B.hc_attn_read), fp(L.attn_norm), fp(B.hc_moe_read), fp(B.ffn_pre_exp_norm),
                                    xn_, shortcut_, xq_, n_embd_, n, rms_eps_, st_, xq_short_);
        else
            nemochonk::hc3_pre_norm(r_, fp(B.hc_attn_read), fp(L.attn_norm), nullptr, nullptr, xn_, nullptr, xq_,
                                    n_embd_, n, rms_eps_, st_);
        if (moe) {
            bool routed_latent = false, host_written = false, latent_rounded = false;
            if (L.gate_inp.type == 0 && L.gate_inp.scale == 1.0f && B.latent_down.type == kTypeQ8_0 &&
                B.latent_down.scale == 1.0f) {
                host_written = router_host_write();
                routed_latent = nemochonk::decode_router_latent(L.gate_inp.p, B.latent_down.p, shortcut_, xq_short_,
                                                                dec_rl_lat_, n_embd_, n_expert_, latent_, st_,
                                                                host_written ? h_dec_log_ : nullptr
#if defined(STRATA_GPU_SYCL)
                                                                , fused_dec() ? xq_lat_ : nullptr
#endif
                                                                );
#if defined(STRATA_GPU_SYCL)
                latent_rounded = routed_latent && fused_dec();
#endif
            }
            if (!routed_latent) {
                host_written = false;
                lin(L.gate_inp, shortcut_, dec_rl_lat_, 1);
                lin(B.latent_down, shortcut_, dec_rl_lat_ + n_expert_, 1, xq_short_);
            }
            if (!host_written)
                ck(cudaMemcpyAsync(h_dec_log_, dec_rl_lat_, ((size_t) n_expert_ + (size_t) latent_) * sizeof(float),
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "router and latent");
#if defined(STRATA_GPU_SYCL)
            ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "moe ready");   // never recorded: dec_graphs()
#else
            // recorded, the event is one of the graph's nodes that this thread may wait for (external), run again
            // with each launch; unrecorded, it is an ordinary event
            cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
            ck(cudaStreamIsCapturing(cs(st_), &capturing), "capture status");
            ck(cudaEventRecordWithFlags((cudaEvent_t) moe_ev_, cs(st_),
                                        capturing == cudaStreamCaptureStatusActive ? cudaEventRecordExternal
                                                                                   : cudaEventRecordDefault),
               "moe ready");
#endif
            if (!latent_rounded) kernels::native_quantize_q8_1(dec_rl_lat_ + n_expert_, xq_lat_, latent_, 1, st_);
        }
        gdp_layer(B, il, n);
        if (B.ffn == Ffn::kNone) {
            nemochonk::hc3_write(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, n_embd_, n, st_);
            return;
        }
        nemochonk::hc3_write_ffn_norm(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, fp(B.hc_ffn_read), fp(L.ffn_norm),
                                      xn_, xq_, n_embd_, n, rms_eps_, st_);
        if (moe) {
            shared_dec(L);
        } else {
            dense_ffn(B, il, n);
            nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, n, st_);
        }
    };
    // A recording holds the scratch's and the state's addresses.  They are the same on every call here, but a window's
    // halves (shift_rows()) or another layout would hand the same call others: then it is made one by one.
    uint64_t at = 1469598103934665603ull;
    for (const void* p : {(const void*) r_, (const void*) xn_, (const void*) xq_, (const void*) xq_short_,
                          (const void*) ao_, (const void*) fo_, (const void*) h_, (const void*) shortcut_,
                          (const void*) gdp_q_, (const void*) gdp_k_, (const void*) gdp_v_, (const void*) gdp_gate_,
                          (const void*) gdp_alpha_, (const void*) gdp_beta_, (const void*) gdp_o_,
                          (const void*) gdp_out_, (const void*) gdp_conv_, (const void*) xq_hid_,
                          (const void*) dec_rl_lat_, (const void*) xq_lat_, (const void*) B.conv_state,
                          (const void*) B.gdp_state, (const void*) h_dec_log_})
        at = (at ^ (uint64_t) (uintptr_t) p) * 1099511628211ull;
    if (dec_rec_at_.size() <= (size_t) il) dec_rec_at_.resize((size_t) il + 1, 0);
    const bool known = !L.heads.empty() && L.heads[0];
    if (dec_graphs() && (!known || dec_rec_at_[(size_t) il] == at)) {
        dec_rec_at_[(size_t) il] = at;
        replay_part(L.heads, 0, front);
    } else {
        static const bool dbg = std::getenv("STRATA_NEMO_GRAPH_DEBUG") != nullptr;
        if (dbg && dec_graphs()) std::fprintf(stderr, "nemo graph: layer %d: other addresses, run one by one\n", il);
        front();
    }
    if (!moe) return;
    decode_wrote_hc3_ = false;
    moe_ffn(B, il, n, true);
    if (!decode_wrote_hc3_) nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, n, st_, h_);
}

void Nemochonk::layer_tail(Layer&, int, int) {}

void Nemochonk::output_rows(int first, int rows, float* h) {
    const bool prof = nprof().mode != 0;
    const double t0 = prof ? nemo_now_ms() : 0.0;
    nemochonk::hc3_head_norm(r_ + (size_t) first * (size_t) streams() * (size_t) n_embd_, fp(hc_head_read_),
                             fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
    if (prof) {
        if (nprof().mode == 1) ck(cudaStreamSynchronize(cs(st_)), "profile");
        nemo_prof_add(18, nemo_now_ms() - t0);
    }
}

// the first product of the feed-forward's normed rows
void Nemochonk::lin_xn(const Dev& w, float* y, int n) {
#if defined(STRATA_GPU_SYCL)
    if (xn_halves_ == n && halves_lin(w, xn_, y, n, mqx_)) return;
#endif
    lin(w, xn_, y, n, xq_);
}

void Nemochonk::dense_ffn(const Block& B, int il, int n) {
    (void) il;
    const bool prof = nprof().mode == 1;
    double t0 = prof ? nemo_now_ms() : 0.0;
    lin_xn(B.ffn_up, h_, n);
    if (n == 1) {
        if (float_matrix(B.ffn_down.type)) {
            nemochonk::sqrelu_clamp(h_, h_, n_ff_, 16.0f, st_);
            lin(B.ffn_down, h_, fo_, 1);
        } else {
            nemochonk::sqrelu_q8_1(h_, xq_hid_, n_ff_, 16.0f, st_);
            lin(B.ffn_down, h_, fo_, 1, xq_hid_);
        }
#if defined(STRATA_GPU_SYCL)
    } else if (halves_product(B.ffn_down, n)) {
        invalidate_mqx();
        nemochonk::sqrelu_half(h_, mqx_, n, n_ff_, 16.0f, st_);
        lin_half(B.ffn_down, h_, fo_, n, mqx_);
#endif
    } else {
        nemochonk::sqrelu_clamp(h_, h_, n * n_ff_, 16.0f, st_);
        lin(B.ffn_down, h_, fo_, n);
    }
    if (prof) {
        ck(cudaStreamSynchronize(cs(st_)), "profile");
        nemo_prof_add(17, nemo_now_ms() - t0);
    }
}

void Nemochonk::gdp_layer(Block& B, int il, int n) {
    (void) il;
    const bool ps = nprof().mode == 1;
    double t0 = ps ? nemo_now_ms() : 0.0;
    auto mark = [&](int slot) {
        if (!ps) return;
        ck(cudaStreamSynchronize(cs(st_)), "profile");
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
    const DecodeMat proj[6] = {
        {&B.wq, gdp_q_}, {&B.wk, gdp_k_}, {&B.wv, gdp_v_},
        {&B.wg, gdp_gate_}, {&B.alpha, gdp_alpha_}, {&B.beta, gdp_beta_},
    };
    if (!(n == 1 && decode_q8_many(n_embd_, proj, 6, xq_, st_))) {
#if defined(STRATA_GPU_SYCL)
        SameX same(*this);
        if (xn_halves_ == n) hold_x(xn_, n_embd_, n, -1, mqx_);
        lin_same_x({{&B.wq, gdp_q_}, {&B.wk, gdp_k_}, {&B.wv, gdp_v_}, {&B.wg, gdp_gate_}, {&B.alpha, gdp_alpha_},
                    {&B.beta, gdp_beta_}}, xn_, n, xq_);
#else
        lin(B.wq, xn_, gdp_q_, n, xq_);
        lin(B.wk, xn_, gdp_k_, n, xq_);
        lin(B.wv, xn_, gdp_v_, n, xq_);
        lin(B.wg, xn_, gdp_gate_, n, xq_);
        lin(B.alpha, xn_, gdp_alpha_, n, xq_);
        lin(B.beta, xn_, gdp_beta_, n, xq_);
#endif
    }
    mark(5);

    const size_t q_channels = h * d, k_channels = r * h * d, v_channels = r * h * v;
    float* qc = gdp_conv_;
    float* kc = qc + n * q_channels;
    float* vc = kc + n * k_channels;
    const float* conv_w = fp(B.conv1d);
    if (rows_step(n)) {
        // --batch: each row is one token of a sequence of its own, with that sequence's convolution and state.
        // The projections above and the output gate and projection below take all the rows at once.
        for (int i = 0; i < n; ++i) {
            const int s = rows_of_[i].seq;
            float* const cst = seq_state(s, B.conv_state);
            float* const gst = seq_state(s, B.gdp_state);
            float* const qi = qc + (size_t) i * q_channels;
            float* const ki = kc + (size_t) i * k_channels;
            float* const vi = vc + (size_t) i * v_channels;
            nemochonk::gdp_conv3_silu_decode(
                gdp_q_ + (size_t) i * q_channels, gdp_k_ + (size_t) i * k_channels, gdp_v_ + (size_t) i * v_channels,
                cst, cst + 3 * q_channels, cst + 3 * (q_channels + k_channels), conv_w, conv_w + 4 * q_channels,
                conv_w + 4 * (q_channels + k_channels), qi, ki, vi, (int) q_channels, (int) k_channels,
                (int) v_channels, st_);
            nemochonk::l2_norm_qk_decode(qi, ki, (int) h, (int) (r * h), (int) d, 1e-6f, 1.0f / sqrtf((float) d),
                                         1.0f, st_);
            nemochonk::gdp_recurrence(qi, ki, vi, gdp_alpha_ + (size_t) i * h, gdp_beta_ + (size_t) i * r * h,
                                      fp(B.ssm_dt), fp(B.ssm_a), gst, gdp_o_ + (size_t) i * h * v, 1, (int) h,
                                      (int) d, (int) v, (int) r, 1e-6f, st_);
        }
        mark(6);
        nemochonk::gdp_gate_norm(gdp_o_, gdp_gate_, fp(B.ssm_norm), gdp_out_, n, (int) h, (int) v, rms_eps_, st_);
        lin(B.wo, gdp_out_, ao_, n);
        mark(8);
        return;
    }
#if defined(STRATA_GPU_SYCL)
    if (n <= 4 && fused_dec()) {
        // several tokens' output is rounded where lin() would round it: xq_hid_ is one token's
        void* const out_xq = n == 1 ? xq_hid_ : (void*) q8_;
        nemochonk::gdp_conv3_norm_decode(gdp_q_, gdp_k_, gdp_v_, B.conv_state, conv_w, qc, (int) h, (int) (r * h), (int) d,
                                         (int) v_channels, 1e-6f, 1.0f / sqrtf((float) d), 1.0f, st_, n,
                                         snap_bits_ ? snap_at_ + (B.conv_state - state_) : nullptr, snap_stride_, snap_bits_);
        mark(6);
        if (nemochonk::gdp_recurrence_gate_q8(qc, kc, vc, gdp_alpha_, gdp_beta_, fp(B.ssm_dt), fp(B.ssm_a), B.gdp_state,
                                              gdp_gate_, fp(B.ssm_norm), gdp_out_, out_xq, (int) h, (int) d, (int) v,
                                              (int) r, rms_eps_, st_, n, snap_bits_ ? snap_at_ + (B.gdp_state - state_) : nullptr,
                                              snap_stride_, snap_bits_)) {
            lin(B.wo, gdp_out_, ao_, n, out_xq);
            mark(8);
            return;
        }
    } else
#endif
    if (n == 1 && !snap_bits_) {   // (a window's half can be one token that leaves its state: conv4_silu() stores it)
        nemochonk::gdp_conv3_silu_decode(
            gdp_q_, gdp_k_, gdp_v_, B.conv_state, B.conv_state + 3 * q_channels,
            B.conv_state + 3 * (q_channels + k_channels), conv_w, conv_w + 4 * q_channels,
            conv_w + 4 * (q_channels + k_channels), qc, kc, vc, (int) q_channels, (int) k_channels, (int) v_channels,
            st_);
        nemochonk::l2_norm_qk_decode(qc, kc, (int) h, (int) (r * h), (int) d, 1e-6f, 1.0f / sqrtf((float) d), 1.0f,
                                     st_);
#if defined(STRATA_GPU_SYCL)
    } else if (!snap_bits_ && halves_room(n) &&
               nemochonk::gdp_conv_norm_batch(gdp_q_, gdp_k_, gdp_v_, B.conv_state, conv_w, qc, (int) h, (int) (r * h), (int) d,
                                              (int) v_channels, n, 1e-6f, 1.0f / sqrtf((float) d), 1.0f, st_)) {
#endif
    } else {
        float* const snap_conv = snap_bits_ ? snap_at_ + (B.conv_state - state_) : nullptr;
        conv4_silu(gdp_q_, B.conv_state, conv_w, qc, (int) q_channels, n, st_, snap_conv, snap_stride_, snap_bits_);
        conv4_silu(gdp_k_, B.conv_state + 3 * q_channels, conv_w + 4 * q_channels, kc, (int) k_channels, n, st_,
                   snap_conv ? snap_conv + 3 * q_channels : nullptr, snap_stride_, snap_bits_);
        conv4_silu(gdp_v_, B.conv_state + 3 * (q_channels + k_channels), conv_w + 4 * (q_channels + k_channels),
                   vc, (int) v_channels, n, st_,
                   snap_conv ? snap_conv + 3 * (q_channels + k_channels) : nullptr, snap_stride_, snap_bits_);
        nemochonk::l2_norm_rows(qc, n * (int) h, (int) d, 1e-6f, 1.0f / sqrtf((float) d), st_);
        nemochonk::l2_norm_rows(kc, n * (int) (r * h), (int) d, 1e-6f, 1.0f, st_);
    }
    mark(6);
    nemochonk::gdp_recurrence(qc, kc, vc, gdp_alpha_, gdp_beta_, fp(B.ssm_dt), fp(B.ssm_a), B.gdp_state,
                              gdp_o_, n, (int) h, (int) d, (int) v, (int) r, 1e-6f, st_,
                              snap_bits_ ? snap_at_ + (B.gdp_state - state_) : nullptr, snap_stride_, snap_bits_);
    if (n == 1) {
        nemochonk::gdp_gate_norm_q8(gdp_o_, gdp_gate_, fp(B.ssm_norm), gdp_out_, xq_hid_, 1, (int) h, (int) v,
                                    rms_eps_, st_);
        lin(B.wo, gdp_out_, ao_, 1, xq_hid_);
#if defined(STRATA_GPU_SYCL)
    } else if (halves_product(B.wo, n)) {
        invalidate_mqx();
        nemochonk::gdp_gate_norm_half(gdp_o_, gdp_gate_, fp(B.ssm_norm), mqx_, n, (int) h, (int) v, rms_eps_, st_);
        lin_half(B.wo, gdp_out_, ao_, n, mqx_);
#endif
    } else {
        nemochonk::gdp_gate_norm(gdp_o_, gdp_gate_, fp(B.ssm_norm), gdp_out_, n, (int) h, (int) v, rms_eps_, st_);
        lin(B.wo, gdp_out_, ao_, n);
    }
    mark(8);
}

void Nemochonk::attn_basinkv_exact(int basin_layer, int64_t pos, int n, const float* q, float* out) {
    BasinKvPool* pool = basinkv_cur();
    if (!pool) throw std::logic_error("Nemochonk BasinKV: missing current sequence pool");
    const int64_t total = pos + n;
    const size_t hq = (size_t) n_head_attn_ * (size_t) head_dim_;
    const float scale = 1.0f / sqrtf((float) head_dim_);
    const Kvq8 empty_q8{};
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * (size_t) n_head_attn_;

    auto run_piece = [&](const float* qp, int64_t p0, int np, bool whole, float* dst_out, float* dst_ml) {
        if (np >= kStageRows) {
            strata::poly::attend_batch(blas_, qp, basin_stage_k_, basin_stage_v_, p0, np, basin_score_,
                                       basin_score_floats_, awork_, dst_out, head_dim_, n_head_attn_, n_kv_attn_,
                                       scale, st_, 0, 0, whole, empty_q8, empty_q8, nullptr, nullptr, 0, nullptr,
                                       dst_ml);
        } else {
            strata::poly::attend(qp, basin_stage_k_, basin_stage_v_, p0, np, basin_score_, basin_chunk_, dst_out,
                                 head_dim_, n_head_attn_, n_kv_attn_, scale, st_, 0, 0, whole, nullptr, 0,
                                 basin_score_floats_, empty_q8, empty_q8, nullptr, basin_score_floats_, dst_ml);
        }
    };

    for (int64_t r0 = 0; r0 < total; r0 += basin_stage_rows_) {
        const int m = (int) std::min<int64_t>(total - r0, basin_stage_rows_);
        const bool first_piece = (r0 == 0);
        pool->materialize_range_f16(basin_layer, (int32_t) r0, m, basin_stage_k_, basin_stage_v_, st_);

        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * (size_t) n_head_attn_) : piece_ml;
            run_piece(q_sub, (pos + t0) - r0, n_causal, false, dst_out, dst_ml);
            if (!first_piece)
                strata::poly::merge_attn_piece(out + (size_t) t0 * hq,
                                               acc_ml + 2 * (size_t) t0 * (size_t) n_head_attn_, part_out_, piece_ml,
                                               n_causal, n_head_attn_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * (size_t) n_head_attn_) : piece_ml;
            run_piece(q_sub, (int64_t) m - n_full, n_full, true, dst_out, dst_ml);
            if (!first_piece)
                strata::poly::merge_attn_piece(out + (size_t) t1 * hq,
                                               acc_ml + 2 * (size_t) t1 * (size_t) n_head_attn_, part_out_, piece_ml,
                                               n_full, n_head_attn_, head_dim_, st_);
        }
    }
}

void Nemochonk::attn_basinkv(Block& B, int il, int n, int64_t pos) {
    (void) il;
    BasinKvPool* pool = basinkv_cur();
    if (!pool) throw std::logic_error("Nemochonk BasinKV: missing current sequence pool");
    const DecodeMat attn_proj[3] = {{&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}};
    if (!(n == 1 && decode_q8_many(n_embd_, attn_proj, 3, xq_, st_))) {
        lin(B.wq_a, xn_, q_, n, xq_);
        lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
    }
    if (n == 1) {
        pool->append_decode_token_f32(B.basin_layer, k_, v_, (int32_t) pos, st_);
    } else if (n <= 4) {
        pool->sync_host_state(st_);
        if ((int32_t) pos < pool->seq_len(B.basin_layer)) pool->truncate_layer(B.basin_layer, (int32_t) pos, st_);
        const size_t kv_s = (size_t) n_kv_attn_ * (size_t) head_dim_;
        for (int t = 0; t < n; ++t)
            pool->append_decode_token_f32(B.basin_layer, k_ + (size_t) t * kv_s, v_ + (size_t) t * kv_s,
                                          (int32_t) (pos + t), st_);
    } else {
        pool->append_prefill_chunk_f32(B.basin_layer, k_, v_, (int32_t) pos, n, st_, false);
    }

    uint16_t* hk = pool->hot_k(B.basin_layer);
    uint16_t* hv = pool->hot_v(B.basin_layer);
    const int res = pool->resident_tokens();
    const float scale = 1.0f / sqrtf((float) head_dim_);

    if (n == 1) {
        const int64_t epos = pool->effective_pos(pos);
        nemochonk::attend(q_, hk, hv, nullptr, 0, 0, 1, epos, 1, n_head_attn_, head_dim_, scale, att_, att_part_, st_);
        pool->submit_lookahead_f32(B.basin_layer, q_, st_);
    } else if (pos + n <= res) {
        nemochonk::attend(q_, hk, hv, nullptr, 0, 0, n, pos, n, n_head_attn_, head_dim_, scale, att_, att_part_, st_);
    } else {
        attn_basinkv_exact(B.basin_layer, pos, n, q_, att_);
        const int prime_cap = std::min(64, pool->config().sparse_blocks);
        if (prime_cap > 0) {
            const float* q_last = q_ + (size_t) (n - 1) * (size_t) n_head_attn_ * (size_t) head_dim_;
            pool->submit_lookahead_f32(B.basin_layer, q_last, st_, prime_cap);
        }
    }
    lin(B.wo_a, att_, ao_, n);
}

// The idx_top_k_ best keys of score_'s rows, tokens pos, pos + 1, ...
void Nemochonk::topk(int32_t* sel, int64_t pos, int rows) {
#if defined(STRATA_GPU_SYCL)
    nemochonk::idx_topk(score_, opt_.max_context, sel, idx_top_k_, idx_top_k_, pos, rows, st_);
#else
    idx_select(score_, opt_.max_context, sel, idx_top_k_, idx_top_k_, 1, pos, rows, st_);
#endif
}

// --batch: the rows are one token each of different sequences, each at its own position, in that sequence's caches.
// The projections and the output projection take all the rows at once; the caches and the attention go row by row.
void Nemochonk::attn_rows(Block& B, int il, int n) {
    (void) il;
    const int kv_dim = n_kv_attn_ * head_dim_;
    const size_t hd = (size_t) n_head_attn_ * (size_t) head_dim_;
    lin(B.wq_a, xn_, q_, n, xq_);
    lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
    lin(B.idx_k, xn_, h_, n, xq_);
    layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, n, idx_norm_eps_, st_);
    layer_norm(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), fo_, n_embd_, n, idx_norm_eps_, st_);
    lin(B.idx_q_b, fo_, idx_q_, n);
    lin(B.idx_proj, xn_, idx_w_, n, xq_);
    static const bool idx4_on = [] {
        const char* v = std::getenv("STRATA_NEMO_IDX4");
        return !(v && v[0] == '0');
    }();
    const float wscale = 1.0f / sqrtf((float) (idx_dim_ * idx_heads_));
    for (int i = 0; i < n; ++i) {
        const int s = rows_of_[i].seq;
        const int64_t pos = rows_of_[i].pos;
        uint16_t* const kc = (uint16_t*) seq_buf(s, B.k_cache);
        uint16_t* const vc = (uint16_t*) seq_buf(s, B.v_cache);
        uint16_t* const ik = (uint16_t*) seq_buf(s, B.idx_keys);
        store_f16(k_ + (size_t) i * kv_dim, kc, kv_dim, pos, 1, st_);
        store_f16(v_ + (size_t) i * kv_dim, vc, kv_dim, pos, 1, st_);
        store_f16(idx_k_ + (size_t) i * idx_dim_, ik, idx_dim_, pos, 1, st_);
        const int dense = (int) std::clamp<int64_t>((int64_t) idx_top_k_ - pos, 0, 1);
        if (dense < 1) {
            const float* qi = idx_q_ + (size_t) i * (size_t) idx_heads_ * (size_t) idx_dim_;
            const float* wi = idx_w_ + (size_t) i * (size_t) idx_heads_;
            if (idx_heads_ == 4 && idx_dim_ == 128 && idx4_on)
                nemochonk::idx_score4(qi, wi, ik, score_, opt_.max_context, 1, pos, wscale, st_);
            else
                nemochonk::idx_score_f16(qi, wi, ik, score_, opt_.max_context, idx_dim_, idx_heads_, pos, 1, wscale,
                                         st_);
            topk(sel_ + (size_t) i * (size_t) idx_top_k_, pos, 1);
        }
        nemochonk::attend(q_ + (size_t) i * hd, kc, vc, sel_ + (size_t) i * (size_t) idx_top_k_, idx_top_k_,
                          idx_top_k_, dense, pos, 1, n_head_attn_, head_dim_, 1.0f / sqrtf((float) head_dim_),
                          att_ + (size_t) i * hd, att_part_, st_);
    }
    lin(B.wo_a, att_, ao_, n);
}

void Nemochonk::attn_layer(Block& B, int il, int n, int64_t pos) {
    if (basinkv_on()) {
        attn_basinkv(B, il, n, pos);
        return;
    }
    if (rows_step(n)) {
        attn_rows(B, il, n);
        return;
    }
    (void) il;
    const bool ps = nprof().mode == 1;
    double t0 = ps ? nemo_now_ms() : 0.0;
    auto mark = [&](int slot) {
        if (!ps) return;
        ck(cudaStreamSynchronize(cs(st_)), "profile");
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    const int kv_dim = n_kv_attn_ * head_dim_;
    const DecodeMat attn_proj[5] = {
        {&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_}, {&B.idx_proj, idx_w_},
    };
    const bool attn_batched = n == 1 && decode_q8_many(n_embd_, attn_proj, 5, xq_, st_);
    if (!attn_batched) {
#if defined(STRATA_GPU_SYCL)
        {
            SameX same(*this);
            if (xn_halves_ == n) hold_x(xn_, n_embd_, n, -1, mqx_);
            lin_same_x({{&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_}, {&B.idx_proj, idx_w_}}, xn_, n, xq_);
        }
#else
        lin(B.wq_a, xn_, q_, n, xq_);
        lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
#endif
        store_f16(k_, B.k_cache, kv_dim, pos, n, st_);
        store_f16(v_, B.v_cache, kv_dim, pos, n, st_);

        // Indexer keys (LayerNorm with bias) and queries.
#if !defined(STRATA_GPU_SYCL)
        lin(B.idx_k, xn_, h_, n, xq_);
#endif
        layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, n, idx_norm_eps_, st_);
        store_f16(idx_k_, B.idx_keys, idx_dim_, pos, n, st_);
        layer_norm(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), fo_, n_embd_, n, idx_norm_eps_, st_);
        lin(B.idx_q_b, fo_, idx_q_, n);
#if !defined(STRATA_GPU_SYCL)
        lin(B.idx_proj, xn_, idx_w_, n, xq_);
#endif
    } else {
        layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, 1, idx_norm_eps_, st_);
        nemochonk::store_f16_3_decode(k_, v_, idx_k_, B.k_cache, B.v_cache, B.idx_keys, kv_dim, idx_dim_, pos, st_);
        layer_norm(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), fo_, n_embd_, 1, idx_norm_eps_, st_);
        lin(B.idx_q_b, fo_, idx_q_, 1);
    }
    mark(9);

    const int dense = (int) std::clamp<int64_t>((int64_t) idx_top_k_ - pos, 0, n);
    if (dense < n) {
        for (int t0 = dense; t0 < n;) {
            const int c = std::min(score_rows_, n - t0);
            static const bool idx4_on = [] {
                const char* v = std::getenv("STRATA_NEMO_IDX4");
                return !(v && v[0] == '0');
            }();
            if (idx_heads_ == 4 && idx_dim_ == 128 && idx4_on) {
                nemochonk::idx_score4(idx_q_ + (size_t) t0 * (size_t) idx_heads_ * (size_t) idx_dim_,
                                      idx_w_ + (size_t) t0 * (size_t) idx_heads_, B.idx_keys, score_,
                                      opt_.max_context, c, pos + t0, 1.0f / sqrtf((float) (idx_dim_ * idx_heads_)),
                                      st_);
            } else {
                nemochonk::idx_score_f16(idx_q_ + (size_t) t0 * (size_t) idx_heads_ * (size_t) idx_dim_,
                                         idx_w_ + (size_t) t0 * (size_t) idx_heads_, B.idx_keys, score_,
                                         opt_.max_context, idx_dim_, idx_heads_, pos + t0, c,
                                         1.0f / sqrtf((float) (idx_dim_ * idx_heads_)), st_);
            }
            topk(sel_ + (size_t) t0 * (size_t) idx_top_k_, pos + t0, c);
            t0 += c;
        }
    }
    mark(10);
    nemochonk::attend(q_, B.k_cache, B.v_cache, sel_, idx_top_k_, idx_top_k_, dense, pos, n, n_head_attn_, head_dim_,
                      1.0f / sqrtf((float) head_dim_), att_, att_part_, st_);
    mark(11);
    lin(B.wo_a, att_, ao_, n);
    mark(12);
}

void Nemochonk::route(int il, const float* logits, int32_t, int* ids, float* w, float* tmp) const {
    const Block& B = blocks_[(size_t) il];
    float* probs = tmp;
    float* pick = tmp + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        const float p = 1.0f / (1.0f + std::exp(-logits[e]));
        probs[e] = p;
        pick[e] = p + B.probs_b[(size_t) e];
    }
    float sum = 0.f;
    // One pass that keeps the best so far in order, the first of equals ahead: the experts the passes below find.
    constexpr int kMost = 16;
    if (n_used_ <= kMost && n_used_ <= n_expert_) {
        float top[kMost];
        int at[kMost], have = 0;
        const int most = n_used_;
        for (int e = 0; e < n_expert_; ++e) {
            const float v = pick[e];
            if (have == most ? !(v > top[most - 1]) : !(v > -INFINITY)) continue;
            int k = have < most ? have++ : most - 1;
            for (; k > 0 && v > top[k - 1]; --k) top[k] = top[k - 1], at[k] = at[k - 1];
            top[k] = v, at[k] = e;
        }
        if (have == most) {
            for (int k = 0; k < most; ++k) ids[k] = at[k], w[k] = probs[at[k]], sum += w[k];
            const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.0f;
            for (int k = 0; k < most; ++k) {
                w[k] /= denom;
                if (w_scale_ != 0.0f) w[k] *= w_scale_;
            }
            return;
        }
    }
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.0f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.0f) w[k] *= w_scale_;
    }
}

bool Nemochonk::gqa_layer_ok(const Layer& L) const {
    if (L.gu2() <= 0 || L.d_bytes == 0 || L.u_type != L.gu_type) return false;
    return kernels::gemm_iq_i8_takes((int) L.gu_type, latent_) &&
           kernels::gemm_iq_i8_takes((int) L.d_type, n_ff_expert_);
}

// Decode's shared expert (ungated squared-ReLU, on the post-mixer normed input).
void Nemochonk::shared_dec(const Layer& L) {
    lin(L.sh_up, xn_, h_, 1, xq_);
    if (float_matrix(L.sh_down.type)) {
        nemochonk::sqrelu_clamp(h_, h_, n_ff_shexp_, 16.0f, st_);
        lin(L.sh_down, h_, fo_, 1);
    } else {
        nemochonk::sqrelu_q8_1(h_, xq_hid_, n_ff_shexp_, 16.0f, st_);
        lin(L.sh_down, h_, fo_, 1, xq_hid_);
    }
}

Nemochonk::ExpertCard Nemochonk::home_experts() const {
    ExpertCard c;
    c.st = st_, c.latent_in = latent_in_, c.latent_out = latent_out_, c.xq_lat = xq_lat_;
    c.dec_hid = dec_hid_, c.dec_out = dec_out_, c.dec_hid_q8 = dec_hid_q8_;
    c.bat_xq_lat = bat_xq_lat_, c.bat_hid_q8 = bat_hid_q8_, c.bat_hid = bat_hid_, c.bat_out = bat_out_;
    c.gqa_xq_in = gqa_xq_in_, c.gqa_xq_hid = gqa_xq_hid_, c.gqa_hid = gqa_hid_, c.gqa_delta = gqa_delta_, c.gqa_desc = gqa_desc_;
    return c;
}

void Nemochonk::cross_scratch(int card) {
    h_cross_out_ = (float*) hmalloc((size_t) n_used_ * (size_t) latent_ * sizeof(float), "nemochonk other card's experts");
    cross_card_ = card;
    OnCard there(card, true);
    ck(cudaStreamCreateWithFlags((cudaStream_t*) &cross_.st, cudaStreamNonBlocking), "nemochonk other card's stream");
    size_t sum = 0;
    const auto get = [&](size_t bytes) {
        void* p = nullptr;
        ck(cudaMalloc(&p, bytes + 256), "nemochonk other card's scratch");
        cross_mem_.push_back(p), sum += bytes + 256;
        return p;
    };
    const size_t f = sizeof(float), lat = (size_t) latent_, ff = (size_t) n_ff_expert_, used = (size_t) n_used_,
                 rows = gqa_max_prompt_rows_, chunk = (size_t) kGpuRouteChunk, slots = (size_t) kernels::kMmvqSlotsMax;
    ExpertCard& c = cross_;
    c.latent_in = (float*) get(rows * lat * f), c.latent_out = (float*) get(rows * lat * f);
    c.xq_lat = get(kernels::native_q8_1_bytes(latent_));
    c.dec_hid = (float*) get(used * ff * f), c.dec_hid_q8 = get(used * kernels::native_q8_1_bytes(n_ff_expert_));
    c.bat_xq_lat = get(64 * kernels::native_q8_1_bytes(latent_));
    c.bat_hid = (float*) get(slots * ff * f), c.bat_hid_q8 = get(slots * kernels::native_q8_1_bytes(n_ff_expert_));
    c.bat_out = (float*) get(slots * lat * f);
    c.gqa_xq_in = get(prompt_xq_bytes(chunk, latent_)), c.gqa_xq_hid = get(prompt_xq_bytes(chunk, n_ff_expert_));
    c.gqa_hid = (float*) get(chunk * ff * f), c.gqa_delta = (float*) get(chunk * lat * f);
    c.gqa_desc = (uint8_t*) get(gqa_desc_bytes_);
    cross_bytes_ = sum;
}

// Two cards that hold every expert: each pair of layers, one a card, trades its experts.  A layer's experts read only
// what its mixer reads, so the other card runs them meanwhile, and neither card holds more than before.  The caches
// stay as they are from here on (expert_cap_): a slot of one engine now holds an expert of the other's.
void Nemochonk::cross_experts() {
    if (!cross_on() || !next_ || static_cast<Nemochonk&>(*next_).next_ || !h_prompt_log_ || opt_.dump) return;
    Nemochonk& o = static_cast<Nemochonk&>(*next_);
    const auto whole = [](const Nemochonk& e) {
        std::vector<int> at;
        for (int il = e.lo_; il < e.hi_ && il < (int) e.blocks_.size(); ++il) {
            const Layer& L = e.layers_[(size_t) il];
            if (e.blocks_[(size_t) il].ffn == Ffn::kMoe && e.gqa_on_ && e.gqa_layer_ok(L) && (int) L.slot.size() == e.n_expert_ &&
                std::all_of(L.slot.begin(), L.slot.end(), [](const uint8_t* s) { return s != nullptr; }))
                at.push_back(il);
        }
        return at;
    };
    const std::vector<int> mine = whole(*this), theirs = whole(o);
    if (mine.empty() || theirs.empty() || !all_cached() || !o.all_cached()) return;
    cross_scratch(o.device_), o.cross_scratch(device_);
    crossed_.assign(layers_.size(), 0), o.crossed_.assign(o.layers_.size(), 0);
    const double t0 = nemo_now_ms();
    constexpr int kAtOnce = 32;
    size_t most = 0;
    for (int il : mine) most = std::max(most, layers_[(size_t) il].gu2() + layers_[(size_t) il].d_bytes);
    uint8_t* const a = (uint8_t*) hmalloc(2 * most * kAtOnce, "nemochonk experts' trade");
    uint8_t* const b = a + most * kAtOnce;
    int pairs = 0;
    for (size_t p = 0; p < std::min(mine.size(), theirs.size()); ++p) {
        Layer &A = layers_[(size_t) mine[p]], &C = o.layers_[(size_t) theirs[p]];
        const size_t bytes = A.gu2() + A.d_bytes;
        if (A.gu_type != C.gu_type || A.d_type != C.d_type || A.gu2() != C.gu2() || A.d_bytes != C.d_bytes) continue;
        for (int e = 0; e < n_expert_; e += kAtOnce) {
            const int m = std::min(kAtOnce, n_expert_ - e);
            const auto copy = [&](Nemochonk& on, Layer& L, uint8_t* host, bool up) {
                OnCard here(on.device_, true);
                for (int k = 0; k < m; ++k) {
                    uint8_t* const s = L.slot[(size_t) (e + k)];
                    uint8_t* const h = host + (size_t) k * bytes;
                    ck(up ? cudaMemcpyAsync(s, h, bytes, cudaMemcpyHostToDevice, cs(on.st_))
                          : cudaMemcpyAsync(h, s, bytes, cudaMemcpyDeviceToHost, cs(on.st_)), "nemochonk experts' trade");
                }
            };
            const auto wait = [&] {
                for (Nemochonk* on : {this, &o}) {
                    OnCard here(on->device_, true);
                    ck(cudaStreamSynchronize(cs(on->st_)), "nemochonk experts' trade");
                }
            };
            copy(*this, A, a, false), copy(o, C, b, false), wait();
            copy(*this, A, b, true), copy(o, C, a, true), wait();
        }
        std::swap(A.slot, C.slot);
        crossed_[(size_t) mine[p]] = 1, o.crossed_[(size_t) theirs[p]] = 1;
        ++pairs;
    }
    hfree(a);
    for (Nemochonk* e : {this, &o}) e->expert_cap_ = e->cached_, e->freeze_experts_ = true;
    {
        OnCard here(o.device_, true);
        o.share_head();
    }
    std::fprintf(stderr, "strata-poly: nemochonk: the experts of %d layers a card run on the other card (%.0f MiB of scratch "
                 "a card, traded in %.1f s)\n", pairs, (double) cross_bytes_ / 1048576.0, (nemo_now_ms() - t0) / 1000.0);
}

// STRATA_SYCL_NEMO_HEAD=0: the output's matrix is the last card's alone.
static bool far_head_on() {
    const char* v = std::getenv("STRATA_SYCL_NEMO_HEAD");
    return !(v && v[0] == '0');
}

// The output's matrix is read whole for every token (Q8_0: 855 MB) while the first card waits: that card gets
// a copy of the last rows, if it has the room.
void Nemochonk::share_head() {
#if defined(STRATA_GPU_SYCL)
    const int in = (int) output_.n_in, out = (int) output_.n_out;
    if (!far_head_on() || cross_card_ < 0 || !output_.p || output_.scale != 1.0f || !kernels::native_mmvq_supported((int) output_.type) ||
        in % 256 || out < 8192)
        return;
    const size_t row = kernels::native_mmvq_weight_bytes((int) output_.type, in, 1), cols = FarHead::kCols;
    FarHead h;
    h.first = FarHead::split(out);
    const int rows = out - h.first;
    const size_t bytes = row * (size_t) rows, need = bytes + cols * ((size_t) in * 8 + (size_t) rows * 4) + 4096;
    {
        OnCard there(cross_card_, true);
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        if (free_b < need + (size_t(512) << 20)) return;
        const auto get = [&](size_t b) {
            void* p = nullptr;
            ck(cudaMalloc(&p, b + 256), "nemochonk the output's rows");
            cross_mem_.push_back(p);
            return p;
        };
        h.w = get(bytes), h.x = (float*) get(cols * (size_t) in * sizeof(float)), h.y = (float*) get(cols * (size_t) rows * sizeof(float));
        h.xq = get(kernels::native_q8_1_bytes(in, (int) cols));
    }
    constexpr size_t kPart = size_t(64) << 20;
    uint8_t* const part = (uint8_t*) hmalloc(std::min(kPart, bytes), "nemochonk the output's rows");
    for (size_t o = 0; o < bytes; o += kPart) {
        const size_t m = std::min(kPart, bytes - o);
        ck(cudaMemcpyAsync(part, (const uint8_t*) output_.p + row * (size_t) h.first + o, m, cudaMemcpyDeviceToHost, cs(st_)), "the output's rows");
        ck(cudaStreamSynchronize(cs(st_)), "the output's rows");
        OnCard there(cross_card_, true);
        ck(cudaMemcpyAsync((uint8_t*) const_cast<void*>(h.w) + o, part, m, cudaMemcpyHostToDevice, cs(cross_.st)), "the output's rows");
        ck(cudaStreamSynchronize(cs(cross_.st)), "the output's rows");
    }
    hfree(part);
    ck(cudaMalloc((void**) &h.near, cols * (size_t) FarHead::split(out) * sizeof(float)), "nemochonk output rows");
    h.h_x = (float*) hmalloc(cols * (size_t) in * sizeof(float), "nemochonk output rows");
    h.h_y = (float*) hmalloc(cols * (size_t) rows * sizeof(float), "nemochonk output rows");
    ck(cudaEventCreateWithFlags((cudaEvent_t*) &h.ev, cudaEventDisableTiming), "nemochonk event");
    far_head_ = h;
    std::fprintf(stderr, "strata-poly: nemochonk: %d of the output's %d rows on the other card too (%.0f MiB)\n", rows, out,
                 (double) need / 1048576.0);
#endif
}

bool Nemochonk::head_two_cards(const Dev& w, const float* x, float* y, int n, const void* xq) {
#if defined(STRATA_GPU_SYCL)
    const FarHead& h = far_head_;
    const int in = (int) w.n_in, at = h.first, far = (int) w.n_out - at;
    if (!h.w || recording_ || n < 1 || n > FarHead::kCols || far < 4096) return false;
    ck(cudaMemcpyAsync(h.h_x, x, (size_t) n * (size_t) in * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "output rows");
    ck(cudaEventRecord((cudaEvent_t) h.ev, cs(st_)), "output rows");
    if (!xq) {
        kernels::native_quantize_q8_1(x, q8_, in, n, st_);
        xq = q8_;
    }
    kernels::native_mmvq((int) w.type, w.p, xq, n == 1 ? y : h.near, in, at, n, st_);
    ck(cudaEventSynchronize((cudaEvent_t) h.ev), "output rows");
    {
        void* const st = cross_.st;
        const size_t bytes = (size_t) n * (size_t) far * sizeof(float);
        ck(cudaMemcpyAsync(h.x, h.h_x, (size_t) n * (size_t) in * sizeof(float), cudaMemcpyHostToDevice, cs(st)), "output rows");
        kernels::native_quantize_q8_1(h.x, h.xq, in, n, st);
        kernels::native_mmvq((int) w.type, h.w, h.xq, h.y, in, far, n, st);
        ck(cudaMemcpyAsync(h.h_y, h.y, bytes, cudaMemcpyDeviceToHost, cs(st)), "output rows");
        ck(cudaStreamSynchronize(cs(st)), "the other card's output rows");
    }
    for (int j = 0; j < n; ++j) {
        float* const to = y + (size_t) j * (size_t) w.n_out;
        if (n > 1)
            ck(cudaMemcpyAsync(to, h.near + (size_t) j * (size_t) at, (size_t) at * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "output rows");
        ck(cudaMemcpyAsync(to + at, h.h_y + (size_t) j * (size_t) far, (size_t) far * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "output rows");
    }
    return true;
#else
    (void) w, (void) x, (void) y, (void) n, (void) xq;
    return false;
#endif
}

// The other card's sums of n values, by way of the host, into this card's latent_out_.
void Nemochonk::cross_back(size_t n) {
    ck(cudaMemcpyAsync(h_prompt_out_, cross_.latent_out, n * sizeof(float), cudaMemcpyDeviceToHost, cs(cross_.st)), "latent out");
    ck(cudaStreamSynchronize(cs(cross_.st)), "the other card's experts");
    ck(cudaMemcpyAsync(latent_out_, h_prompt_out_, n * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "latent out");
}

void Nemochonk::moe_ffn(const Block& B, int il, int n, bool shared_done) {
    const bool crossed = (size_t) il < crossed_.size() && crossed_[(size_t) il];
    const ExpertCard X = crossed ? cross_ : home_experts();
    Layer& L = layers_[(size_t) il];
    const int pmode = nprof().mode;
    const bool ps = pmode == 1;
    const double moe_h0 = pmode ? nemo_now_ms() : 0.0;
    if (n == 1) {
        // Decode: the router logits and latent input were queued before the mixer; start the shared expert on the
        // card, wait only for those small copies, then batch cached experts through MmvqSlots and compute uncached
        // experts on the CPU while the card finishes the mixer and shared expert.
        dec_ids_.resize((size_t) n_used_);
        dec_w_.resize((size_t) n_used_);
        dec_tmp_.resize(2 * (size_t) n_expert_);
        const double r0 = pmode ? nemo_now_ms() : 0.0;
        if (!shared_done) shared_dec(L);
        const double w0 = pmode ? nemo_now_ms() : 0.0;
        ck(cudaEventSynchronize((cudaEvent_t) moe_ev_), "moe ready");
        if (pmode) nemo_prof_add(20, nemo_now_ms() - w0);
        route(il, h_dec_log_, tok_ ? tok_[0] : -1, dec_ids_.data(), dec_w_.data(), dec_tmp_.data());
        if (pmode) nemo_prof_add(13, nemo_now_ms() - r0);
        int32_t cid[64];
        float cw[64];
        int nc = 0;
        dec_cpu_.clear();
        for (int k = 0; k < n_used_; ++k) {
            const int e = dec_ids_[(size_t) k];
            const float w = dec_w_[(size_t) k];
            if (e < 0 || e >= n_expert_ || w == 0.f) continue;
            const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
            if (ui < use_.size()) ++use_[ui];
            if (n_swap_ > 0 && ui < recent_.size()) recent_[ui] += 1.f;
            if (L.slot[(size_t) e]) {
                cid[nc] = e;
                cw[nc] = w;
                ++nc;
                ++stats_.gpu_experts;
            } else {
                CpuExpert c{};
                c.gate = c.up = L.exp_gate + (size_t) e * L.gu_stride;
                c.down = L.exp_down + (size_t) e * L.d_bytes;
                c.weight = w;
                c.row = 0;
                dec_cpu_.push_back(c);
                ++stats_.cpu_experts;
            }
        }
        static const bool dec_stats = [] {
            const char* v = std::getenv("STRATA_NEMO_DECODE_STATS");
            return v != nullptr && v[0] != '0';
        }();
        if (dec_stats)
            std::fprintf(stderr, "nemo decode il=%d gpu=%d cpu=%d\n", il, nc, (int) dec_cpu_.size());
        const double g0 = pmode ? nemo_now_ms() : 0.0;
        if (nc > 0) {
            // on the other card the latent input comes from the host's copy, and the outputs go back to host memory
            if (crossed) kernels::native_quantize_q8_1(h_dec_lat_, X.xq_lat, latent_, 1, X.st);
            float* const out = crossed ? h_cross_out_ : X.dec_out;
            kernels::MmvqSlots up{}, down{};
            for (int j = 0; j < nc; ++j) {
                up.w[j] = L.slot[(size_t) cid[j]];
                up.x[j] = X.xq_lat;
                up.y[j] = X.dec_hid + (size_t) j * (size_t) n_ff_expert_;
            }
            const bool one_up = nc > 1 && kernels::native_mmvq_slots((int) L.gu_type, up, nc, latent_, n_ff_expert_, X.st);
            if (!one_up)
                for (int j = 0; j < nc; ++j)
                    kernels::native_mmvq((int) L.gu_type, up.w[j], up.x[j], up.y[j], latent_, n_ff_expert_, 1, X.st);
            nemochonk::sqrelu_q8_1(X.dec_hid, X.dec_hid_q8, nc * n_ff_expert_, 16.0f, X.st);
            const size_t q8h = kernels::native_q8_1_bytes(n_ff_expert_);
            for (int j = 0; j < nc; ++j) {
                down.w[j] = (const uint8_t*) L.slot[(size_t) cid[j]] + L.gu2();
                down.x[j] = (const uint8_t*) X.dec_hid_q8 + (size_t) j * q8h;
                down.y[j] = out + (size_t) j * (size_t) latent_;
            }
            const bool one_down =
                nc > 1 && kernels::native_mmvq_slots((int) L.d_type, down, nc, n_ff_expert_, latent_, X.st);
            if (!one_down)
                for (int j = 0; j < nc; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_expert_, latent_, 1,
                                         X.st);
            if (crossed) ck(cudaStreamSynchronize(cs(X.st)), "the other card's experts");
        }
        const float* const gpu_out = crossed ? h_cross_out_ : dec_out_;
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(21, nemo_now_ms() - g0);
        }
        const double c0 = pmode ? nemo_now_ms() : 0.0;
        const bool cpu_any = !dec_cpu_.empty();
        if (cpu_any) {
            strata::poly::cpu_experts(*workers_, dec_cpu_.data(), (int) dec_cpu_.size(), 1, (int) L.gu_type,
                                      (int) L.u_type, (int) L.d_type, latent_, n_ff_expert_, h_dec_lat_, 16.0f, false,
                                      h_dec_cpu_, nullptr, nullptr, nullptr, 0.f, 0.f, true);
            ck(cudaMemcpyAsync(lat_cpu_dev_, h_dec_cpu_, (size_t) latent_ * sizeof(float), cudaMemcpyHostToDevice,
                               cs(st_)), "latent out");
        }
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(19, nemo_now_ms() - c0);
        }
        const double o0 = pmode ? nemo_now_ms() : 0.0;
        bool fused_epilogue = false;
        if ((nc > 0 || cpu_any) && float_matrix(B.latent_up.type)) {
            nemochonk::decode_moe_combine_norm(gpu_out, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr,
                                               fp(B.routed_norm), latent_out_, latent_, rms_eps_, st_);
            lin(B.latent_up, latent_out_, h_, 1);
            if (!B.hc_ffn_mix.p) axpy(h_, 1.0f, fo_, n_embd_, true, st_);
        } else {
            if ((nc > 0 || cpu_any) && B.hc_ffn_mix.p && B.latent_up.type == kTypeQ8_0 && B.latent_up.scale == 1.0f)
                fused_epilogue = nemochonk::decode_moe_combine_latent_hc3(
                    gpu_out, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr, fp(B.routed_norm), B.latent_up.p, r_, fo_,
                    fp(B.hc_ffn_mix), fp(B.hc_ffn_write), xq_lat_, n_embd_, latent_, rms_eps_, st_);
            if (!fused_epilogue && (nc > 0 || cpu_any)) {
                nemochonk::decode_moe_combine_norm_q8(gpu_out, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr,
                                                      fp(B.routed_norm), xq_lat_, latent_, rms_eps_, st_);
                lin(B.latent_up, latent_out_, h_, 1, xq_lat_);
                if (!B.hc_ffn_mix.p) axpy(h_, 1.0f, fo_, n_embd_, true, st_);
            }
        }
        decode_wrote_hc3_ = fused_epilogue;
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(16, nemo_now_ms() - o0);
            nemo_prof_add(23, nemo_now_ms() - moe_h0);
        }
        return;
    }
    // Shared expert: ungated squared-ReLU, reads the post-mixer normed input (xn_).
    const double sh0 = pmode ? nemo_now_ms() : 0.0;
    lin_xn(L.sh_up, h_, n);
#if defined(STRATA_GPU_SYCL)
    if (halves_product(L.sh_down, n)) {
        invalidate_mqx();
        nemochonk::sqrelu_half(h_, mqx_, n, n_ff_shexp_, 16.0f, st_);
        lin_half(L.sh_down, h_, fo_, n, mqx_);
    } else
    if (n <= 4 && fused_dec() && n_ff_shexp_ % 32 == 0 && !float_matrix(L.sh_down.type)) {
        nemochonk::sqrelu_q8_1(h_, q8_, n * n_ff_shexp_, 16.0f, st_);
        lin(L.sh_down, h_, fo_, n, q8_);
    } else
#endif
    {
        nemochonk::sqrelu_clamp(h_, h_, n * n_ff_shexp_, 16.0f, st_);
        lin(L.sh_down, h_, fo_, n);
    }
    if (pmode) {
        if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
        nemo_prof_add(14, nemo_now_ms() - sh0);
    }

    // Router logits on the pre-mixer normed shortcut.
    const double rt0 = pmode ? nemo_now_ms() : 0.0;
    const size_t ne = (size_t) n_expert_;
    const bool pre = pre_routed_ == n;   // layer_head() launched these ahead of the mixer
    pre_routed_ = 0;
    std::vector<float> hlog_own;
    const float* hlog = h_prompt_log_;
    if (pre) {
        ck(cudaEventSynchronize((cudaEvent_t) moe_ev_), "router");
    } else {
        lin(L.gate_inp, shortcut_, rl_, n);
        hlog_own.resize((size_t) n * ne);
        hlog = hlog_own.data();
        ck(cudaMemcpyAsync(hlog_own.data(), rl_, hlog_own.size() * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "router");
        ck(cudaStreamSynchronize(cs(st_)), "router");
    }
    const double rh0 = pmode ? nemo_now_ms() : 0.0;
    std::vector<int32_t> ids((size_t) n * (size_t) n_used_);
    std::vector<float> ws((size_t) n * (size_t) n_used_);
    const auto route_one = [&](int t) {
        static thread_local std::vector<float> tmp;
        if (tmp.size() < 2 * ne) tmp.resize(2 * ne);
        route(il, hlog + (size_t) t * ne, tok_ ? tok_[(size_t) t] : -1, ids.data() + (size_t) t * n_used_,
              ws.data() + (size_t) t * n_used_, tmp.data());
    };
    constexpr int kRouteRows = 32;   // a token is a microsecond or two: too little for a task
    if (workers_ && n >= 64)
        workers_->run((n + kRouteRows - 1) / kRouteRows, [&](int b) {
            for (int t = b * kRouteRows; t < std::min(n, (b + 1) * kRouteRows); ++t) route_one(t);
        });
    else
        for (int t = 0; t < n; ++t) route_one(t);
    if (pmode) {
        nemo_prof_add(13, nemo_now_ms() - rt0);
        nemo_prof_add(27, nemo_now_ms() - rh0);
    }

    if (!pre) lin(B.latent_down, shortcut_, latent_in_, n);

    if (n >= 64) {
        // Prompt batch: uncached experts run grouped on the CPU; VRAM-resident experts and a streamed subset of
        // the hot uncached experts run on the card through the int8/WMMA grouped GEMM (gemm_iq_i8_grouped),
        // in route chunks.  The streamed experts are copied from host RAM on a copy thread into a device staging
        // ring while the CPU computes the remaining low-use experts, overlapping PCIe with the CPU work.
        const size_t nl = (size_t) n * (size_t) latent_;
        const double ex0 = pmode ? nemo_now_ms() : 0.0;
        float* lin_h = h_prompt_in_;
        float* lat_h = h_prompt_out_;
        if (!pre) {
            ck(cudaMemcpyAsync(lin_h, latent_in_, nl * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "latent input");
            ck(cudaStreamSynchronize(cs(st_)), "latent input");
        }
        const double cp0 = pmode ? nemo_now_ms() : 0.0;
        const bool use_gpu = gqa_on_ && gqa_layer_ok(L) && gqa_desc_ != nullptr &&
                             (size_t) n <= gqa_max_prompt_rows_ && (L.gu2() % 16) == 0 &&
                             (L.d_bytes % 16) == 0;
        prompt_ce_.clear();
        prompt_ce_.reserve((size_t) n * (size_t) n_used_);
        g_chunks_.clear();
        s_slot_.assign((size_t) n_expert_, -1);
        if (use_gpu) {
            g_counts_.assign((size_t) n_expert_, 0);
            g_all_exp_.clear();
            g_all_tok_.clear();
            g_all_wf_.clear();
        }
        s_cpu_counts_.assign((size_t) n_expert_, 0);
        // First pass: collect VRAM-resident routes and count the cold routes of each expert.
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used_; ++k) {
                const int e = ids[(size_t) t * n_used_ + k];
                const float w = ws[(size_t) t * n_used_ + k];
                if (e < 0 || e >= n_expert_ || w == 0.f) continue;
                const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
                if (ui < use_.size()) ++use_[ui];
                if (use_gpu && L.slot[(size_t) e]) {
                    ++stats_.gpu_experts;
                    g_all_exp_.push_back(e);
                    g_all_tok_.push_back(t);
                    g_all_wf_.push_back(w);
                    ++g_counts_[(size_t) e];
                } else {
                    ++s_cpu_counts_[(size_t) e];
                }
            }
        }
        const int total_resident = use_gpu ? (int) g_all_tok_.size() : 0;
        // Streamed-expert cache shared across the layer-major prompt calls of one read: a staged expert stays in its
        // slot for the next call of the same layer, so only misses are copied from host RAM.  Among the cold experts
        // with routes now, cache hits cost no copy and misses pay an estimated stream_min_uses_ worth of routes;
        // the top slots by net benefit are selected.
        struct StreamCand {
            int benefit;
            int uses;
            int e;
            int slot;   // -1 for a miss
        };
        std::vector<std::pair<int, int>> copy_list;   // (slot, expert) misses to copy
        std::vector<StreamCand> sc;
        int stream_hits = 0;
        if (use_gpu && stream_on_ && gqa_stage_ != nullptr && gqa_stage_slots_ > 0) {
            if (stage_layer_ != il) {
                stage_layer_ = il;
                std::fill(stage_slot_exp_.begin(), stage_slot_exp_.end(), -1);
                std::fill(stage_slot_epoch_.begin(), stage_slot_epoch_.end(), -1);
                stage_epoch_ = 0;
            }
            ++stage_epoch_;
            std::vector<int> cache_slot((size_t) n_expert_, -1);
            for (size_t sl = 0; sl < stage_slot_exp_.size(); ++sl)
                if (stage_slot_exp_[sl] >= 0) cache_slot[(size_t) stage_slot_exp_[sl]] = (int) sl;
            sc.reserve(128);
            for (int e = 0; e < n_expert_; ++e) {
                const int u = s_cpu_counts_[(size_t) e];
                if (u <= 0) continue;
                const int sl = cache_slot[(size_t) e];
                if (sl >= 0) {
                    sc.push_back({u, u, e, sl});
                } else if (u > stream_min_uses_) {
                    sc.push_back({u - stream_min_uses_, u, e, -1});
                }
            }
            std::sort(sc.begin(), sc.end(), [](const StreamCand& a, const StreamCand& b) {
                if (a.benefit != b.benefit) return a.benefit > b.benefit;
                return a.e < b.e;
            });
            if (sc.size() > gqa_stage_slots_) sc.resize(gqa_stage_slots_);
            std::vector<uint8_t> used(stage_slot_exp_.size(), 0);
            for (const StreamCand& c : sc) {
                if (c.slot >= 0) {
                    s_slot_[(size_t) c.e] = c.slot;
                    used[(size_t) c.slot] = 1;
                    stage_slot_epoch_[(size_t) c.slot] = stage_epoch_;
                    ++stream_hits;
                }
            }
            // Free slots for misses, least recently used first (empty slots have epoch -1).
            std::vector<int> free_slots;
            free_slots.reserve(stage_slot_exp_.size());
            for (size_t sl = 0; sl < stage_slot_exp_.size(); ++sl)
                if (!used[sl]) free_slots.push_back((int) sl);
            std::sort(free_slots.begin(), free_slots.end(), [&](int a, int b) {
                return stage_slot_epoch_[(size_t) a] < stage_slot_epoch_[(size_t) b];
            });
            size_t fi = 0;
            for (const StreamCand& c : sc) {
                if (c.slot >= 0) continue;
                if (fi >= free_slots.size()) break;
                const int sl = free_slots[fi++];
                s_slot_[(size_t) c.e] = sl;
                stage_slot_exp_[(size_t) sl] = c.e;
                stage_slot_epoch_[(size_t) sl] = stage_epoch_;
                copy_list.emplace_back(sl, c.e);
            }
        }
        int n_selected_stream = 0;
        for (int e = 0; e < n_expert_; ++e)
            if (s_slot_[(size_t) e] >= 0) ++n_selected_stream;
        const bool any_stream = n_selected_stream > 0;
        if (any_stream) {
            s_counts_.assign((size_t) n_expert_, 0);
            s_all_exp_.clear();
            s_all_tok_.clear();
            s_all_wf_.clear();
            s_all_exp_.reserve((size_t) n * (size_t) n_used_ / 2);
            s_all_tok_.reserve((size_t) n * (size_t) n_used_ / 2);
            s_all_wf_.reserve((size_t) n * (size_t) n_used_ / 2);
        }
        // Second pass: cold routes become streamed GPU routes or CPU experts.
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used_; ++k) {
                const int e = ids[(size_t) t * n_used_ + k];
                const float w = ws[(size_t) t * n_used_ + k];
                if (e < 0 || e >= n_expert_ || w == 0.f) continue;
                if (use_gpu && L.slot[(size_t) e]) continue;
                if (any_stream && s_slot_[(size_t) e] >= 0) {
                    ++stats_.gpu_experts;
                    s_all_exp_.push_back(e);
                    s_all_tok_.push_back(t);
                    s_all_wf_.push_back(w);
                    ++s_counts_[(size_t) e];
                } else {
                    ++stats_.cpu_experts;
                    CpuExpert c{};
                    c.gate = c.up = L.exp_gate + (size_t) e * L.gu_stride;
                    c.down = L.exp_down + (size_t) e * L.d_bytes;
                    c.weight = w;
                    c.row = t;
                    prompt_ce_.push_back(c);
                }
            }
        }
        const int total_stream = any_stream ? (int) s_all_tok_.size() : 0;
        auto group_routes = [&](std::vector<int>& counts, const std::vector<int32_t>& all_exp,
                                const std::vector<int32_t>& all_tok, const std::vector<float>& all_wf,
                                std::vector<int32_t>& grouped_tok, std::vector<float>& grouped_w,
                                std::vector<int>& off, std::vector<int>& cursor, std::vector<PromptGroup>& groups) {
            const int total = (int) all_tok.size();
            off.resize((size_t) n_expert_ + 1);
            int acc = 0;
            for (int e = 0; e < n_expert_; ++e) {
                off[(size_t) e] = acc;
                acc += counts[(size_t) e];
            }
            off[(size_t) n_expert_] = acc;
            cursor.resize((size_t) n_expert_);
            for (int e = 0; e < n_expert_; ++e) cursor[(size_t) e] = off[(size_t) e];
            grouped_tok.resize((size_t) total);
            grouped_w.resize((size_t) total);
            for (int i = 0; i < total; ++i) {
                const int e = all_exp[(size_t) i];
                const int p = cursor[(size_t) e]++;
                grouped_tok[(size_t) p] = all_tok[(size_t) i];
                grouped_w[(size_t) p] = all_wf[(size_t) i];
            }
            groups.clear();
            for (int e = 0; e < n_expert_; ++e)
                if (counts[(size_t) e] > 0) groups.push_back({e, off[(size_t) e], counts[(size_t) e]});
        };
        g_tok_count_.resize((size_t) n);
        g_tok_cursor_.resize((size_t) n);
        auto build_chunks = [&](const std::vector<PromptGroup>& groups, const std::vector<int32_t>& gtok,
                                const std::vector<float>& gw, uintptr_t base, auto&& offset_of, bool streamed) {
            size_t gi = 0;
            int g_at = 0;
            const size_t chunk_cap = (size_t) kGpuRouteChunk;
            while (gi < groups.size()) {
                const size_t ci = g_chunks_.size();
                if (ci >= gqa_max_chunks_) break;
                uint8_t* ch = gqa_desc_h_ + ci * gqa_desc_chunk_bytes_;
                int32_t* bounds = (int32_t*) (ch + gqa_off_bounds_);
                int32_t* rtok = (int32_t*) (ch + gqa_off_tok_);
                float* rw = (float*) (ch + gqa_off_w_);
                int rows = 0, mats = 0, max_rows = 0;
                bounds[0] = 0;
                g_ch_exp_.clear();
                g_ch_cnt_.clear();
                while (gi < groups.size() && (size_t) rows < chunk_cap) {
                    const PromptGroup& gr = groups[gi];
                    const int avail = gr.count - g_at;
                    const int take = (int) std::min<size_t>((size_t) avail, chunk_cap - (size_t) rows);
                    if (take <= 0) break;
                    std::memcpy(rtok + rows, gtok.data() + gr.start + g_at, (size_t) take * sizeof(int32_t));
                    std::memcpy(rw + rows, gw.data() + gr.start + g_at, (size_t) take * sizeof(float));
                    g_ch_exp_.push_back(gr.e);
                    g_ch_cnt_.push_back(take);
                    rows += take;
                    bounds[mats + 1] = rows;
                    ++mats;
                    if (take > max_rows) max_rows = take;
                    g_at += take;
                    if (g_at >= gr.count) {
                        ++gi;
                        g_at = 0;
                    }
                }
                if (rows == 0) break;
                int64_t* at_up = (int64_t*) (ch + gqa_off_at_up_);
                int64_t* at_down = (int64_t*) (ch + gqa_off_at_down_);
                for (int k = 0; k < mats; ++k) {
                    at_up[k] = offset_of(g_ch_exp_[(size_t) k]);
                    at_down[k] = at_up[k] + (int64_t) L.gu2();
                }
                int32_t* tok_off = (int32_t*) (ch + gqa_off_tok_off_);
                int32_t* pos_idx = (int32_t*) (ch + gqa_off_pos_idx_);
                float* pos_w = (float*) (ch + gqa_off_pos_w_);
                std::fill(g_tok_count_.begin(), g_tok_count_.begin() + n, 0);
                for (int i = 0; i < rows; ++i) ++g_tok_count_[(size_t) rtok[i]];
                tok_off[0] = 0;
                for (int t = 0; t < n; ++t) tok_off[t + 1] = tok_off[t] + g_tok_count_[(size_t) t];
                for (int t = 0; t < n; ++t) g_tok_cursor_[(size_t) t] = tok_off[t];
                for (int i = 0; i < rows; ++i) {
                    const int t = rtok[i];
                    const int p = g_tok_cursor_[(size_t) t]++;
                    pos_idx[p] = i;
                    pos_w[p] = rw[i];
                }
                g_chunks_.push_back({base, rows, mats, max_rows, streamed});
            }
        };
        if (total_resident > 0) {
            group_routes(g_counts_, g_all_exp_, g_all_tok_, g_all_wf_, g_grouped_tok_, g_grouped_w_, g_off_,
                         g_cursor_, g_groups_);
            uintptr_t base = ~(uintptr_t) 0;
            for (const PromptGroup& gr : g_groups_) {
                const uintptr_t sp = (uintptr_t) L.slot[(size_t) gr.e];
                if (sp < base) base = sp;
            }
            build_chunks(g_groups_, g_grouped_tok_, g_grouped_w_, base,
                         [&](int e) { return (int64_t) ((uintptr_t) L.slot[(size_t) e] - base); }, false);
        } else {
            g_groups_.clear();
        }
        const int n_res_chunks = (int) g_chunks_.size();
        if (total_stream > 0) {
            group_routes(s_counts_, s_all_exp_, s_all_tok_, s_all_wf_, s_grouped_tok_, s_grouped_w_, s_off_,
                         s_cursor_, s_groups_);
            build_chunks(s_groups_, s_grouped_tok_, s_grouped_w_, (uintptr_t) gqa_stage_,
                         [&](int e) {
                             return (int64_t) s_slot_[(size_t) e] * (int64_t) gqa_slot_stride_;
                         },
                         true);
        } else {
            s_groups_.clear();
        }
        const int n_total_chunks = (int) g_chunks_.size();
        const int n_stream_chunks = n_total_chunks - n_res_chunks;
        auto launch_chunk = [&](int ci) {
            const PromptChunk& pc = g_chunks_[(size_t) ci];
            uint8_t* ch = X.gqa_desc + (size_t) ci * gqa_desc_chunk_bytes_;
            const int32_t* bounds = (const int32_t*) (ch + gqa_off_bounds_);
            const int64_t* at_up = (const int64_t*) (ch + gqa_off_at_up_);
            const int64_t* at_down = (const int64_t*) (ch + gqa_off_at_down_);
            const int32_t* rtok = (const int32_t*) (ch + gqa_off_tok_);
            const int32_t* tok_off = (const int32_t*) (ch + gqa_off_tok_off_);
            const int32_t* pos_idx = (const int32_t*) (ch + gqa_off_pos_idx_);
            const float* pos_w = (const float*) (ch + gqa_off_pos_w_);
            const void* wbase = (const void*) pc.base;
            nemochonk::i8_quantize_q8(X.latent_in, rtok, latent_, pc.rows, latent_, X.gqa_xq_in, X.st);
            bool activated = false;
#if defined(STRATA_GPU_SYCL)
            activated = kernels::gemm_iq_i8_grouped_sqrelu((int) L.gu_type, wbase, n_ff_expert_, latent_, X.gqa_xq_in, pc.rows, bounds,
                                                           pc.mats, pc.max_rows, X.gqa_xq_hid, 16.0f, X.st, at_up);
#endif
            if (!activated) {
                if (!kernels::gemm_iq_i8_grouped((int) L.gu_type, wbase, L.gu_stride, n_ff_expert_, latent_, X.gqa_xq_in,
                                                 pc.rows, bounds, pc.mats, pc.max_rows, nullptr, X.gqa_hid, n_ff_expert_,
                                                 X.st, nullptr, at_up))
                    throw std::runtime_error("nemochonk: grouped prompt up failed");
                nemochonk::sqrelu_i8_quantize_q8(X.gqa_hid, pc.rows, n_ff_expert_, X.gqa_xq_hid, 16.0f, X.st);
            }
            if (!kernels::gemm_iq_i8_grouped((int) L.d_type, wbase, L.d_bytes, latent_, n_ff_expert_, X.gqa_xq_hid,
                                             pc.rows, bounds, pc.mats, pc.max_rows, nullptr, X.gqa_delta, latent_, X.st,
                                             nullptr, at_down))
                throw std::runtime_error("nemochonk: grouped prompt down failed");
            nemochonk::gqa_reduce(X.gqa_delta, tok_off, pos_idx, pos_w, n, latent_, X.latent_out, X.st);
        };
        if (n_total_chunks > 0) {
            ck(cudaMemcpyAsync(X.gqa_desc, gqa_desc_h_, (size_t) n_total_chunks * gqa_desc_chunk_bytes_,
                               cudaMemcpyHostToDevice, cs(X.st)),
               "prompt gpu descriptors");
            if (crossed)
                ck(cudaMemcpyAsync(X.latent_in, lin_h, nl * sizeof(float), cudaMemcpyHostToDevice, cs(X.st)), "latent input");
            ck(cudaMemsetAsync(X.latent_out, 0, nl * sizeof(float), cs(X.st)), "latent out zero");
            for (int ci = 0; ci < n_res_chunks; ++ci) launch_chunk(ci);
        }
        static const bool route_stats = [] {
            const char* v = std::getenv("STRATA_NEMO_ROUTES");
            return v != nullptr && v[0] != '0';
        }();
        std::thread copy_thr;
        cudaError_t copy_err = cudaSuccess;
        std::atomic<double> copy_elapsed{0.0};
        const double copy_t0 = route_stats ? nemo_now_ms() : 0.0;
        if (!copy_list.empty()) {
            copy_thr = std::thread([&]() {
                int dev = 0;
                (void) cudaGetDevice(&dev);
                (void) cudaSetDevice(dev);
                const cudaStream_t cst = cs(gqa_copy_st_);
                for (const auto& cp : copy_list) {
                    const int e = cp.second;
                    const uint8_t* src_up = L.exp_gate + (size_t) e * L.gu_stride;
                    const uint8_t* src_dn = L.exp_down + (size_t) e * L.d_bytes;
                    uint8_t* dst = (uint8_t*) gqa_stage_ + (size_t) cp.first * gqa_slot_stride_;
                    cudaError_t err = cudaMemcpyAsync(dst, src_up, L.gu_bytes, cudaMemcpyHostToDevice, cst);
                    if (err == cudaSuccess)
                        err = cudaMemcpyAsync(dst + L.gu2(), src_dn, L.d_bytes, cudaMemcpyHostToDevice, cst);
                    if (err != cudaSuccess) {
                        copy_err = err;
                        return;
                    }
                }
                copy_err = cudaStreamSynchronize(cst);
                if (route_stats) copy_elapsed.store(nemo_now_ms() - copy_t0, std::memory_order_relaxed);
            });
        }
        const bool cpu_any = !prompt_ce_.empty();
        if (route_stats) {
            int cpu_uniq = 0;
            std::vector<int> seen((size_t) n_expert_, 0);
            for (const auto& c : prompt_ce_) {
                const int e = (int) ((c.gate - L.exp_gate) / L.gu_stride);
                if (!seen[(size_t) e]) {
                    seen[(size_t) e] = 1;
                    ++cpu_uniq;
                }
            }
            std::fprintf(stderr,
                         "nemo routes il=%d n=%d gpu_routes=%d stream_routes=%d cpu_routes=%d gpu_experts=%d "
                         "stream_experts=%d hits=%d copies=%d cpu_experts=%d chunks=%d+%d\n",
                         il, n, total_resident, total_stream, (int) prompt_ce_.size(), (int) g_groups_.size(),
                         n_selected_stream, stream_hits, (int) copy_list.size(), cpu_uniq, n_res_chunks,
                         n_stream_chunks);
        }
        const double cc0 = pmode ? nemo_now_ms() : 0.0;
        if (cpu_any)
            strata::poly::cpu_experts(*workers_, prompt_ce_.data(), (int) prompt_ce_.size(), n, (int) L.gu_type,
                                      (int) L.u_type, (int) L.d_type, latent_, n_ff_expert_, lin_h, 16.0f, false,
                                      lat_h, nullptr, nullptr, nullptr, 0.f, 0.f, true);
        if (pmode) nemo_prof_add(19, nemo_now_ms() - cc0);
        const double join_t0 = route_stats ? nemo_now_ms() : 0.0;
        if (copy_thr.joinable()) copy_thr.join();
        if (route_stats)
            std::fprintf(stderr, "nemo stream il=%d selected=%d hits=%d misses=%d bytes=%.1fMiB copy=%.2f join=%.2f ms\n",
                         il, n_selected_stream, stream_hits, (int) copy_list.size(),
                         (double) copy_list.size() * (double) gqa_slot_stride_ / 1048576.0,
                         copy_elapsed.load(std::memory_order_relaxed), nemo_now_ms() - join_t0);
        if (copy_err != cudaSuccess) ck(copy_err, "streamed expert copy");
        for (int ci = n_res_chunks; ci < n_total_chunks; ++ci) launch_chunk(ci);
        if (crossed) {   // every expert is on the other card: no streamed ones and none on the CPU
            if (n_total_chunks > 0) cross_back(nl);
            else ck(cudaMemsetAsync(latent_out_, 0, nl * sizeof(float), cs(st_)), "latent out zero");
        } else if (n_total_chunks > 0) {
            if (cpu_any) {
                ck(cudaMemcpyAsync(gqa_cpu_dev_, lat_h, nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
                   "latent cpu");
                axpy(gqa_cpu_dev_, 1.0f, latent_out_, (int) nl, true, st_);
            }
        } else if (cpu_any) {
            ck(cudaMemcpyAsync(latent_out_, lat_h, nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "latent out");
            ck(cudaStreamSynchronize(cs(st_)), "latent out");
        }
        if (pmode) {
            nemo_prof_add(15, nemo_now_ms() - ex0);
            nemo_prof_add(24, nemo_now_ms() - cp0);
        }
        const double o0 = pmode ? nemo_now_ms() : 0.0;
        rms_norm(latent_out_, fp(B.routed_norm), latent_out_, latent_, n, rms_eps_, st_);
        lin(B.latent_up, latent_out_, h_, n);
        axpy(h_, 1.0f, fo_, n * n_embd_, true, st_);
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(16, nemo_now_ms() - o0);
            nemo_prof_add(23, nemo_now_ms() - moe_h0);
        }
        return;
    }

    const size_t few = (size_t) n * (size_t) latent_;
    if (crossed) {
        if (!pre) {
            ck(cudaMemcpyAsync(h_prompt_in_, latent_in_, few * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "latent input");
            ck(cudaStreamSynchronize(cs(st_)), "latent input");
        }
        ck(cudaMemcpyAsync(X.latent_in, h_prompt_in_, few * sizeof(float), cudaMemcpyHostToDevice, cs(X.st)), "latent input");
    }
    ck(cudaMemsetAsync(X.latent_out, 0, few * sizeof(float), cs(X.st)), "latent out");

    // A few rows (--batch's step, the end of a prompt): the cached experts of all the rows go through the slots
    // launches, up to 32 routes each, as decode's one row does; the CPU's experts read the latent rows meanwhile.
    struct SmallRoute {
        int t;
        int e;
        float w;
    };
    std::vector<SmallRoute> gpu_routes;
    std::vector<CpuExpert> cpu_jobs;
    gpu_routes.reserve((size_t) n * (size_t) n_used_);
    cpu_jobs.reserve((size_t) n * (size_t) n_used_);
    for (int t = 0; t < n; ++t) {
        for (int k = 0; k < n_used_; ++k) {
            const int e = ids[(size_t) t * n_used_ + k];
            const float w = ws[(size_t) t * n_used_ + k];
            if (e < 0 || e >= n_expert_ || w == 0.f) continue;
            const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
            if (ui < use_.size()) ++use_[ui];
            if (L.slot[(size_t) e]) {
                ++stats_.gpu_experts;
                gpu_routes.push_back({t, e, w});
            } else {
                ++stats_.cpu_experts;
                CpuExpert c{};
                c.gate = c.up = L.exp_gate + (size_t) e * L.gu_stride;
                c.down = L.exp_down + (size_t) e * L.d_bytes;
                c.weight = w;
                c.row = t;
                cpu_jobs.push_back(c);
            }
        }
    }
    const bool small_cpu = !cpu_jobs.empty();
    if (small_cpu) {
        ck(cudaMemcpyAsync(h_prompt_in_, latent_in_, (size_t) n * (size_t) latent_ * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "latent input");
        ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "latent input");
    }
    if (!gpu_routes.empty()) {
        const size_t q8l = kernels::native_q8_1_bytes(latent_), q8h = kernels::native_q8_1_bytes(n_ff_expert_);
        for (int r0 = 0; r0 < n; r0 += kernels::kMmvqSlotsMax) {
            const int m = std::min(kernels::kMmvqSlotsMax, n - r0);
            kernels::native_quantize_q8_1(X.latent_in + (size_t) r0 * (size_t) latent_,
                                          (uint8_t*) X.bat_xq_lat + (size_t) r0 * q8l, latent_, m, X.st);
        }
        for (size_t c0 = 0; c0 < gpu_routes.size(); c0 += (size_t) kernels::kMmvqSlotsMax) {
            const int cnt = (int) std::min<size_t>((size_t) kernels::kMmvqSlotsMax, gpu_routes.size() - c0);
            kernels::MmvqSlots up{}, down{};
            for (int j = 0; j < cnt; ++j) {
                const SmallRoute& R = gpu_routes[c0 + (size_t) j];
                up.w[j] = L.slot[(size_t) R.e];
                up.x[j] = (const uint8_t*) X.bat_xq_lat + (size_t) R.t * q8l;
                up.y[j] = X.bat_hid + (size_t) j * (size_t) n_ff_expert_;
            }
            const bool one_up = cnt > 1 && kernels::native_mmvq_slots((int) L.gu_type, up, cnt, latent_, n_ff_expert_, X.st);
            if (!one_up)
                for (int j = 0; j < cnt; ++j)
                    kernels::native_mmvq((int) L.gu_type, up.w[j], up.x[j], up.y[j], latent_, n_ff_expert_, 1, X.st);
            nemochonk::sqrelu_q8_1(X.bat_hid, X.bat_hid_q8, cnt * n_ff_expert_, 16.0f, X.st);
            for (int j = 0; j < cnt; ++j) {
                const SmallRoute& R = gpu_routes[c0 + (size_t) j];
                down.w[j] = (const uint8_t*) L.slot[(size_t) R.e] + L.gu2();
                down.x[j] = (const uint8_t*) X.bat_hid_q8 + (size_t) j * q8h;
                down.y[j] = X.bat_out + (size_t) j * (size_t) latent_;
            }
            const bool one_down =
                cnt > 1 && kernels::native_mmvq_slots((int) L.d_type, down, cnt, n_ff_expert_, latent_, X.st);
            if (!one_down)
                for (int j = 0; j < cnt; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_expert_, latent_, 1,
                                         X.st);
            for (int j = 0; j < cnt; ++j) {
                const SmallRoute& R = gpu_routes[c0 + (size_t) j];
                axpy(X.bat_out + (size_t) j * (size_t) latent_, R.w, X.latent_out + (size_t) R.t * (size_t) latent_,
                     latent_, true, X.st);
            }
        }
    }
    if (crossed) cross_back(few);
    if (small_cpu) {
        const size_t nl = (size_t) n * (size_t) latent_;
        ck(cudaEventSynchronize((cudaEvent_t) moe_ev_), "latent input");
        std::fill(h_prompt_out_, h_prompt_out_ + nl, 0.f);
        strata::poly::cpu_experts(*workers_, cpu_jobs.data(), (int) cpu_jobs.size(), n, (int) L.gu_type,
                                  (int) L.u_type, (int) L.d_type, latent_, n_ff_expert_, h_prompt_in_, 16.0f, false,
                                  h_prompt_out_, nullptr, nullptr, nullptr, 0.f, 0.f, true);
        ck(cudaMemcpyAsync(bat_cpu_dev_, h_prompt_out_, nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
           "latent cpu");
        axpy(bat_cpu_dev_, 1.0f, latent_out_, (int) nl, true, st_);
    }
    rms_norm(latent_out_, fp(B.routed_norm), latent_out_, latent_, n, rms_eps_, st_);
    lin(B.latent_up, latent_out_, h_, n);
    axpy(h_, 1.0f, fo_, n * n_embd_, true, st_);
}

void Nemochonk::attn_store_only(Block& B, int n, int64_t pos) {
    if (n <= 0) return;
    lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        if (n == 1) {
            pool->append_decode_token_f32(B.basin_layer, k_, v_, (int32_t) pos, st_);
        } else if (n <= 4) {
            pool->sync_host_state(st_);
            if ((int32_t) pos < pool->seq_len(B.basin_layer)) pool->truncate_layer(B.basin_layer, (int32_t) pos, st_);
            const size_t kv_s = (size_t) n_kv_attn_ * (size_t) head_dim_;
            for (int t = 0; t < n; ++t)
                pool->append_decode_token_f32(B.basin_layer, k_ + (size_t) t * kv_s, v_ + (size_t) t * kv_s,
                                              (int32_t) (pos + t), st_);
        } else {
            pool->append_prefill_chunk_f32(B.basin_layer, k_, v_, (int32_t) pos, n, st_, false);
        }
        return;
    }
    const int kv_dim = n_kv_attn_ * head_dim_;
    store_f16(k_, B.k_cache, kv_dim, pos, n, st_);
    store_f16(v_, B.v_cache, kv_dim, pos, n, st_);
    lin(B.idx_k, xn_, h_, n, xq_);
    layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, n, idx_norm_eps_, st_);
    store_f16(idx_k_, B.idx_keys, idx_dim_, pos, n, st_);
}

void Nemochonk::block_rows(int64_t pos, int n) {
    if (!draft_ || n <= 0) return;
    attn_store_only(blocks_[(size_t) n_layer_], n, pos);
}

void Nemochonk::on_zero_draft_gap(int64_t from, int64_t to) {
    (void) from;
    if (!draft_ || !basinkv_on()) return;
    BasinKvPool* pool = basinkv_cur();
    if (!pool) return;
    const Block& B = blocks_[(size_t) n_layer_];
    if (B.basin_layer >= 0) pool->pad_zeros_to(B.basin_layer, (int32_t) to, st_);
}

void Nemochonk::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);

    rms_norm(x, fp(B.ffn_pre_exp_norm), shortcut_, n_embd_, 1, rms_eps_, st_);
    bool routed_latent = false;
    if (L.gate_inp.type == 0 && L.gate_inp.scale == 1.0f && B.latent_down.type == kTypeQ8_0 &&
        B.latent_down.scale == 1.0f)
        routed_latent = nemochonk::decode_router_latent(L.gate_inp.p, B.latent_down.p, shortcut_, nullptr, dec_rl_lat_,
                                                        n_embd_, n_expert_, latent_, st_);
    if (!routed_latent) {
        lin(L.gate_inp, shortcut_, dec_rl_lat_, 1);
        lin(B.latent_down, shortcut_, dec_rl_lat_ + n_expert_, 1);
    }
    ck(cudaMemcpyAsync(h_dec_log_, dec_rl_lat_, ((size_t) n_expert_ + (size_t) latent_) * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "draft router and latent");
    ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "draft moe ready");
    kernels::native_quantize_q8_1(dec_rl_lat_ + n_expert_, xq_lat_, latent_, 1, st_);

    attn_layer(B, n_layer_, 1, pos_ + i);
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    tok_ = nullptr;
    moe_ffn(B, n_layer_, 1);
    axpy(fo_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
    Dev head = output_;
    head.n_out = draft_rows();
    lin(head, own, logits_, 1);
    finish_logits(logits_, 1);
}

}  // namespace strata::poly
