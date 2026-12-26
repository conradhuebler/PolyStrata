// src/poly/nemochonk.hpp - Mistral 5 Nano (NemoChonk 95B-A7B; llama.cpp architecture "nemochonk").
//
// Text and pictures, single-card implementation for NemoChonk GGUFs (MXFP4_MOE experts and other GGUF quantizations).
//   * 40 blocks: 32 Gated DeltaProduct mixers, 8 full-MQA attention layers, 28 MoE FFNs and 4 dense FFNs;
//   * three-stream wide residual with per-layer read/write/mix weights;
//   * latent (768-wide) ungated quantized MoE experts with shortcut routing and one shared expert;
//   * DSA-style top-2048 token-position indexer for the attention layers.
#pragma once

#include "cpu_experts.hpp"
#include "basinkv.hpp"
#include "engine.hpp"

#include <cstdint>
#include <vector>

namespace strata::poly {

class Nemochonk final : public Engine {
public:
    ~Nemochonk() override;
    bool sees() const override { return true; }
    size_t card_row_bytes() const override;
    std::string row_format_tag() const override;
    bool prepare_save_rows(int64_t end) override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void on_loaded() override;
    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return true; }
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 3; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override { (void) il, (void) n, (void) ids, (void) w; return false; }
    void moe_shared(const Layer& L, int il, int n) override { (void) L, (void) il, (void) n; }
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void load_extra(const uint8_t* src, int64_t pos) override { (void) src, (void) pos; }
    void block_rows(int64_t pos, int n) override;
    void draft_step(int32_t token, int i) override;
    void on_zero_draft_gap(int64_t from, int64_t to) override;
    bool custom_moe_in_head() const override { return true; }
    int peer_handoff() const override;
    /// --batch: layer_head() takes the rows of several sequences in one call (rows_of_, seq_state(), seq_buf()).
    /// BasinKV keeps its per-sequence pools and runs the rows one at a time.
    bool batch_heads() const override { return opt_.batch > 0 && !basinkv_on(); }

private:
    enum class Mixer { kNone = 0, kGdp, kAttn };
    enum class Ffn { kNone = 0, kDense, kMoe };

    struct Block {
        Mixer mixer = Mixer::kNone;
        Ffn ffn = Ffn::kNone;
        // Three-stream wide-residual weights (host copies stay on the device as F32).
        Dev hc_attn_read, hc_attn_write, hc_attn_mix;
        Dev hc_ffn_read, hc_ffn_write, hc_ffn_mix;
        Dev hc_moe_read, ffn_pre_exp_norm;

        // GDP mixer
        Dev wq, wk, wv, wg, wo, conv1d, alpha, beta, ssm_a, ssm_dt, ssm_norm;
        float* conv_state = nullptr;   ///< 3 * gdp_channels in state_
        float* gdp_state = nullptr;    ///< heads * v_dim * dim in state_
        size_t state_off = 0;          ///< floats from state_
        size_t state_len = 0;          ///< conv_state + gdp_state floats

        // Full attention + indexer
        Dev wq_a, wk_a, wv_a, wo_a;
        Dev idx_k, idx_q_norm, idx_q_norm_b, idx_q_b, idx_k_norm, idx_k_norm_b, idx_proj;
        int basin_layer = -1;
        uint16_t* k_cache = nullptr;   ///< [max_context, 256] fp16
        uint16_t* v_cache = nullptr;   ///< [max_context, 256] fp16
        uint16_t* idx_keys = nullptr;  ///< [max_context, 128] fp16

        // Dense FFN
        Dev ffn_up, ffn_down;

        // MoE layer extras (router/shared/expert pointers live in Layer)
        Dev latent_down, latent_up, routed_norm;
        std::vector<float> probs_b;    ///< ffn_gate_inp bias in score/logit space
    };

    bool router_host_write() const;
    void gdp_layer(Block& B, int il, int n);
    void attn_layer(Block& B, int il, int n, int64_t pos);
    void attn_store_only(Block& B, int n, int64_t pos);
    void topk(int32_t* sel, int64_t pos, int rows);
    void attn_rows(Block& B, int il, int n);
    /// True: step() hands layer_head() rows of other sequences than the bound one (or several), each with its own state.
    bool rows_step(int n) const { return rows_of_ && !(n == 1 && rows_of_[0].seq == bound()); }
    void attn_basinkv(Block& B, int il, int n, int64_t pos);
    void attn_basinkv_exact(int basin_layer, int64_t pos, int n, const float* q, float* out);
    bool basinkv_on() const { return opt_.basinkv; }
    BasinKvPool* basinkv_of(int seq) const noexcept {
        return (seq >= 0 && (size_t) seq < basinkvs_.size()) ? basinkvs_[(size_t) seq].get() : nullptr;
    }
    BasinKvPool* basinkv_cur() const noexcept { return basinkv_of(bound()); }
    void dense_ffn(const Block& B, int il, int n);
    void moe_ffn(const Block& B, int il, int n, bool shared_done = false);
    void shared_dec(const Layer& L);
    void layer_head_dec(Layer& L, Block& B, int il);
    bool dec_graphs() const;
    std::vector<uint64_t> dec_rec_at_;   ///< per layer: the addresses layer_head_dec()'s recording was made with
    int latent_dim() const { return latent_; }
    bool gqa_layer_ok(const Layer& L) const;

    Dev hc_head_read_;
    std::vector<Block> blocks_;
    std::vector<Mixer> mixer_of_;
    std::vector<Ffn> ffn_of_;
    std::vector<int> kv_of_;
    std::vector<int> ff_of_;
    std::vector<int> exp_ff_of_;

    int n_head_attn_ = 0, n_kv_attn_ = 0, head_dim_ = 0;
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0;
    float idx_norm_eps_ = 1e-6f;
    int gdp_heads_ = 0, gdp_dim_ = 0, gdp_v_dim_ = 0, gdp_r_ = 3, gdp_channels_ = 0;
    int latent_ = 768, n_ff_dense_ = 12288, n_ff_expert_ = 4096;
    float w_scale_ = 3.16f;
    bool w_norm_ = true, router_bias_on_logits_ = false;
    bool has_attn_ = false;
    size_t rec_n_calc_ = 0;
    int n_gdp_ = 0, n_attn_ = 0;
    int score_rows_ = 1;

    // device scratch
    float* hc_cur_ = nullptr;
    float* shortcut_ = nullptr;
    float* tmp_embd_ = nullptr;
    float *gdp_q_ = nullptr, *gdp_k_ = nullptr, *gdp_v_ = nullptr, *gdp_gate_ = nullptr, *gdp_alpha_ = nullptr,
          *gdp_beta_ = nullptr, *gdp_o_ = nullptr, *gdp_out_ = nullptr, *gdp_conv_ = nullptr;
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr, *idx_k_ = nullptr, *idx_q_ = nullptr,
          *idx_w_ = nullptr, *score_ = nullptr;
    float* att_part_ = nullptr;   ///< split-K decode attention partials: heads * 32 * (head_dim + 2) floats
    int32_t* sel_ = nullptr;
    float *latent_in_ = nullptr, *latent_out_ = nullptr, *hid_ = nullptr, *expert_out_ = nullptr;
    float* dec_rl_lat_ = nullptr;   ///< decode: router logits | latent input, contiguous for one D2H copy
    void *xq_lat_ = nullptr, *xq_hid_ = nullptr, *xq_short_ = nullptr;
    int xn_halves_ = 0;   // the rows of xn_ that lie in mqx_ as halves (a prompt batch on SYCL)
    void lin_xn(const Dev& w, float* y, int n);
#if defined(STRATA_GPU_SYCL)
    size_t halves_room(int n) const;
    bool halves_product(const Dev& w, int n) const;
    bool halves_lin(const Dev& w, const float* x, float* y, int n, const void* xh);
#endif
    bool decode_wrote_hc3_ = false;
    // Decode's batched cached experts and CPU output staging (n == 1).
    float *dec_hid_ = nullptr, *dec_out_ = nullptr, *lat_cpu_dev_ = nullptr;
    float *bat_hid_ = nullptr, *bat_out_ = nullptr, *bat_cpu_dev_ = nullptr;   // 2..63 rows: slots launches, CPU rows
    void *bat_xq_lat_ = nullptr, *bat_hid_q8_ = nullptr;
    void* dec_hid_q8_ = nullptr;
    void* moe_ev_ = nullptr;
    float *h_dec_log_ = nullptr, *h_dec_lat_ = nullptr, *h_dec_cpu_ = nullptr;   // pinned (hmalloc)
    std::vector<int32_t> dec_ids_;
    std::vector<float> dec_w_, dec_tmp_;
    std::vector<CpuExpert> dec_cpu_;

    // Prompt MoE: VRAM-resident experts run through gemm_iq_i8_grouped in chunks while the CPU runs the rest.
#if defined(STRATA_GPU_SYCL)
    static constexpr int kGpuRouteChunk = 2048;
#else
    static constexpr int kGpuRouteChunk = 512;
#endif
    struct PromptGroup {
        int e;
        int start;
        int count;
    };
    struct PromptChunk {
        uintptr_t base;
        int rows, mats, max_rows;
        bool streamed;
    };
    bool gqa_inited_ = false, gqa_on_ = false;
    size_t gqa_max_prompt_rows_ = 0;
    void *gqa_xq_in_ = nullptr, *gqa_xq_hid_ = nullptr;
    float *gqa_hid_ = nullptr, *gqa_delta_ = nullptr, *gqa_cpu_dev_ = nullptr;
    uint8_t *gqa_desc_ = nullptr, *gqa_desc_h_ = nullptr;   // device descriptor block and its pinned copy
    size_t gqa_off_bounds_ = 0, gqa_off_at_up_ = 0, gqa_off_at_down_ = 0, gqa_off_tok_ = 0, gqa_off_w_ = 0,
           gqa_off_tok_off_ = 0, gqa_off_pos_idx_ = 0, gqa_off_pos_w_ = 0;
    size_t gqa_desc_chunk_bytes_ = 0, gqa_desc_bytes_ = 0, gqa_max_chunks_ = 0;
    float *h_prompt_in_ = nullptr, *h_prompt_out_ = nullptr;   // pinned prompt input/output staging
    float* h_prompt_log_ = nullptr;   ///< pinned: a prompt batch's router logits, read before its mixer ran (SYCL)
    /// What the routed experts' launches of a call write, on the card that holds the layer's experts.
    struct ExpertCard {
        void* st = nullptr;
        float *latent_in = nullptr, *latent_out = nullptr;                       ///< a batch's rows
        void* xq_lat = nullptr;                                                  ///< one token's latent input, rounded
        float *dec_hid = nullptr, *dec_out = nullptr;                            ///< one token's experts
        void* dec_hid_q8 = nullptr;
        void *bat_xq_lat = nullptr, *bat_hid_q8 = nullptr;                       ///< a few rows' (up to 63)
        float *bat_hid = nullptr, *bat_out = nullptr;
        void *gqa_xq_in = nullptr, *gqa_xq_hid = nullptr;                        ///< a prompt batch's
        float *gqa_hid = nullptr, *gqa_delta = nullptr;
        uint8_t* gqa_desc = nullptr;
    };
    ExpertCard home_experts() const;
    void cross_experts();
    void cross_scratch(int card);
    void cross_back(size_t n);
    void share_head();
    bool head_two_cards(const Dev& w, const float* x, float* y, int n, const void* xq) override;
    bool head_shared() const override { return far_head_.w != nullptr; }
    /// The output's rows from `first` on, in cross_mem_: that card's products of up to kCols rows go by the host.
    struct FarHead {
        static constexpr int kCols = 8;
        const void* w = nullptr;
        int first = 0;
        /// The rows this card takes of the first `out`: a few more than half, as the other's come later.
        static int split(int out) { return (int) ((int64_t) out * 52 / 100) / 64 * 64; }
        float *x = nullptr, *y = nullptr;       ///< there
        void* xq = nullptr;
        float *near = nullptr;                  ///< here: several rows' products of the first outputs
        float *h_x = nullptr, *h_y = nullptr;   ///< pinned
        void* ev = nullptr;
    } far_head_;
    /// Two cards, SYCL: a layer's experts lie on the other card, which runs them while this one runs the mixer.
    ExpertCard cross_;
    int cross_card_ = -1;
    size_t cross_bytes_ = 0;
    std::vector<uint8_t> crossed_;     ///< per layer: slot points to the other card
    std::vector<void*> cross_mem_;     ///< cross_'s memory, on cross_card_
    float* h_cross_out_ = nullptr;     ///< pinned: one token's experts from the other card
    int pre_routed_ = 0;              ///< the rows whose router and latent input layer_head() has launched already
    std::vector<CpuExpert> prompt_ce_;
    std::vector<int> g_counts_, g_off_, g_cursor_, g_tok_count_, g_tok_cursor_, g_ch_exp_, g_ch_cnt_;
    std::vector<int32_t> g_all_exp_, g_all_tok_, g_grouped_tok_, g_all_w_;   // g_all_w_ bits of float
    std::vector<float> g_all_wf_, g_grouped_w_;
    std::vector<PromptGroup> g_groups_;
    std::vector<PromptChunk> g_chunks_;
    // Streamed cold experts: a device ring of expert slots filled asynchronously from host RAM while the CPU
    // computes the low-use experts; the card runs the streamed experts through the same grouped int8 GEMM.
    void* gqa_stage_ = nullptr;
    void* gqa_copy_st_ = nullptr;
    size_t gqa_stage_slots_ = 0, gqa_slot_stride_ = 0;
    int stage_layer_ = -1, stage_epoch_ = 0;
    std::vector<int> stage_slot_exp_, stage_slot_epoch_;
    bool stream_on_ = true;
    int stream_min_uses_ = 12;
    std::vector<int> s_counts_, s_off_, s_cursor_, s_slot_, s_cpu_counts_;
    std::vector<int32_t> s_all_exp_, s_all_tok_, s_grouped_tok_;
    std::vector<float> s_all_wf_, s_grouped_w_;
    std::vector<PromptGroup> s_groups_;
    bool caches_ready_ = false;

    // BasinKV (opt_.basinkv): replaces flat FP16 K/V/idx caches with hot VRAM slab + compressed host pool.
    std::shared_ptr<BasinKvBlockStore> basin_store_;
    std::vector<std::unique_ptr<BasinKvPool>> basinkvs_;
    uint16_t *basin_stage_k_ = nullptr, *basin_stage_v_ = nullptr;
    float *part_out_ = nullptr, *part_ml_ = nullptr, *awork_ = nullptr, *basin_score_ = nullptr;
    size_t basin_score_floats_ = 0;
    int basin_stage_rows_ = 2048, basin_chunk_ = 256;
};

}  // namespace strata::poly
