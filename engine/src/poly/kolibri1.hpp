// src/poly/kolibri1.hpp - Aleph Alpha's Kolibri 1 (llama.cpp architecture "kolibri1").
//
// One residual stream, and attention in every layer: 48 query heads over 4 key heads of 128 values each, every
// head's queries and keys normed.  Four layers in five turn the normed queries and keys by their position and keep
// their keys and values in a ring of the window's tokens; the fifth in every five attends every token so far and
// has no position at all (RNoPE).  A sandwich norm around each of a layer's two parts: the residual is normed
// before the attention and the attention's own output after it, and the same around the experts.
//
// Every layer's FFN is the same mixture: 384 routed experts and one ungated shared expert of its own beside them,
// and the six a token takes are picked on the router's scores and the selection bias, then weighted by the
// sigmoid of the bare scores, which are not made to sum to one.  The output matrix is its own, not the token
// table's, so the logits are read as they come.
//
// Bienenelfe 1.1 (published at first as Kolibri 1.1) is the same model with three changes, which a file shows by its
// attention.indexer keys: the first layers have a dense FFN in place of the experts; the fifth layer of every five
// attends sparsely, each token its first 8 and last 128 keys and the 2,048 others its routing picks, over keys and
// values rounded to NVFP4; and some of those layers have no keys and values of their own but read an earlier layer's.
// The routing is the first key head's 12 query heads over that head's keys, both rounded to NVFP4.  An indexer layer
// sets the pool the picks are made from: every key, or for a token that sees more than 1,024 whole blocks of 16 keys
// the 1,024 blocks with the best mean key; the sparse layers after it pick from that pool.  SYCL only so far.
#pragma once

#include "engine.hpp"
#include "swa_ring_watermark.hpp"
#include "strata/poly/kernels.hpp"

namespace strata::poly {

class Kolibri1 final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    int64_t live_trim_floor() const override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
#if defined(STRATA_GPU_SYCL)
    bool moe_sum_later(int n) const override { return fused_ && n >= 1 && n < 32 && whole_rec_ && !bell_ && !rows_of_; }
    bool fused_ = false;   ///< a decoded token's small kernels in one launch where they follow each other
#endif
    size_t extra_bytes() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void save_extra_only(uint8_t* dst) override;
    bool burst_needs_extra(int t) const override;
    void restore_extra_only(const uint8_t* src, int64_t pos) override;
    void on_reset() override;
    void on_copy_seq(int from, int to) override;
    void on_seq_write(int seq, int64_t end_pos) override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }

private:
    friend struct SaveExtraOnlyTestAccess;

    /// A layer's weights beside the ones every architecture has (Layer), and its caches.
    struct Block {
        bool swa = false;   ///< attends a sliding window; its caches are rings and it turns its queries and keys
        int n_rot = 0;      ///< the values of a head the rotary embedding turns (0: none, as the full layers')
        Dev wq, wk, wv, wo, q_norm, k_norm, post_attn, post_ffn;
        // Bienenelfe 1.1
        bool sparse = false;    ///< attends its sink, recent and selected keys, over keys and values rounded to NVFP4
        bool indexer = false;   ///< a sparse layer that sets the pool its and the following sparse layers' picks are from
        bool own_kv = true;     ///< it has keys and values of its own; else keys and vals are layer kv_src's
        int kv_src = -1;        ///< the layer whose keys and values it attends (itself with own_kv)
        bool dense = false;     ///< a dense FFN in place of the experts
        Dev ffn_gate, ffn_up, ffn_down;
        uint16_t* keys = nullptr;   ///< rows of n_kv * head_dim, fp16: max_context of them, or ring_ in a window layer
        uint16_t* vals = nullptr;
        // --kv q8_0 keeps those rows as ggml Q8_0 instead: n_kv * head_dim int8 codes and an fp16 scale a 32-value
        // block, in two arrays a side so that a reader's four codes are one aligned load (store_q8).  A layer has
        // either the pair above or the pairs below, never both.
        int8_t* k_codes = nullptr;      ///< n_kv * head_dim codes a row, back to back
        uint16_t* k_scales = nullptr;   ///< n_kv * head_dim / 32 halves a row, one a block
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        std::vector<float> probs_b;   ///< what each expert's selection adds to its score
        Dev probs_b_dev;              ///< the same on the card, for a prompt batch's routing
    };

    bool q8() const { return opt_.kv_format == KvFmt::kQ8_0; }
    void attn(Block& B, int64_t pos, int n, const void* xq_in, bool xq_is_half);
    void attn_rows(Block& B, int n, const void* xq_in, bool xq_is_half);
    void attn_sparse(Block& B, int64_t pos, int n, const long long* at);
    void attn_sparse_row(Block& B, int i);
    void dense_tail(Layer& L, int il, int n);
    void store(const float* x, uint16_t* cache, const Block& B, int64_t pos, int n);
    void store_q8(const float* x, int8_t* codes, uint16_t* scales, const Block& B, int64_t pos, int n);
    void save_ring(const Block& B, int64_t pos, uint8_t*& dst);
    template <class F>
    void window_runs(int64_t pos, F&& f) const;

    std::vector<Block> blocks_;   ///< one a layer of layers_
    std::vector<uint8_t> swa_;    ///< per layer: a window layer (blocks_ takes its own copy on each pass)
    int n_full_ = 0;              ///< the full layers this engine runs: their rows the card's rows hold
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0;
    float theta_scale_ = 0;   ///< a rotary pair turns by position * theta_scale^pair
    int window_ = 0;          ///< the tokens a window layer attends, the token itself among them
    int ring_ = 0;            ///< rows of a window layer's caches: the window and a call's tokens
    int keep_ = 0;            ///< rows of a window layer a sequence's state keeps
    int n_swa_ = 0;           ///< window layers this card runs
    SwaRingWatermark swa_wm_; ///< per-sequence earliest intact row in SWA rings
    int chunk_ = 1;           ///< tokens the attention takes at a time
    /// All the floats score_ holds, attend()'s part_floats: SYCL's kernels need a little more than its contract's room when
    /// chunk_ is small (a context of 262,144 tokens).  Only SYCL is told.
    size_t score_room() const {
#if defined(STRATA_GPU_SYCL)
        return (size_t) chunk_ * n_head_ * opt_.max_context;
#else
        return 0;
#endif
    }

    // Bienenelfe 1.1's sparse attention (sparse_: the file has it)
    bool sparse_ = false;
    int n_dense_lead_ = 0;            ///< the first layers with a dense FFN
    int top_k_ = 0, pool_block_ = 0, pool_blocks_ = 0;   ///< attention.indexer.top_k, the keys of a block, a pool's blocks
    std::vector<uint8_t> indexer_;    ///< per layer: it sets the pool
    std::vector<int> kv_src_;         ///< per layer: the layer whose keys and values it attends
    float* qr_ = nullptr;             ///< a call's queries rounded to NVFP4: the routing reads their first heads
    float* blk_ = nullptr;            ///< the blocks' mean keys of the indexer layer a call is in
    uint32_t* pool_ = nullptr;        ///< pool_rows_ tokens' pools, a bit a block, pool_words_ words each
    int pool_rows_ = 0, pool_words_ = 0;
    int32_t* sel_ = nullptr;          ///< a call's selections: their number and top_k_ rows a token

    // device scratch
    float *qraw_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr,
          *score_ = nullptr;
    float* awork_ = nullptr;   ///< a prompt batch's attention (attend_batch)
    float* q8w_ = nullptr;     ///< --kv q8_0: a prompt batch's K and V blocks, dequantized to fp16 (kwork | vwork)
    size_t work_halves_ = 0;   ///< the halves of each of q8w_'s two halves (kQ8WorkRows rows at most)
    int8_t* q8c_ = nullptr;    ///< STRATA_KV_INT8: this call's queries as codes for attend_int8's dp4a
    uint16_t* q8d_ = nullptr;  ///< and their deltas
};

}  // namespace strata::poly
