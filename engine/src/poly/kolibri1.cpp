// src/poly/kolibri1.cpp - the layers of Kolibri 1.  The reference for the math is llama.cpp's kolibri1 graph
// (src/models/kolibri1.cpp), and for Bienenelfe 1.1 its bienenelfe1 graph (src/models/bienenelfe1.cpp) and
// transformers' bienenelfe1_1.
#include "kolibri1.hpp"

#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr size_t kScoreFloats = size_t(40) << 20;  // the attention's scores of the tokens it takes at a time
// A q8 prompt batch's product reads a block of keys at a time; before each block its K and V rows are dequantized
// into an fp16 workspace of this many rows.  Bounded, so it does not grow with the context: the natural block is
// about 16/3 * head_dim rows, well under this, so real prompts take the same products the fp16 path takes.
constexpr size_t kQ8WorkRows = 2048;
// llama.cpp's LLM_EXPERT_GATING_FUNC_TYPE_SIGMOID_LOGIT_ADD as the GGUF counts it: the gates are the sigmoid of the
// scores, the pick is on the scores and the selection bias, and the weights are the gates alone.
constexpr int64_t kGatingSigmoidLogitAdd = 5;
// route_rows()'s gate for it, its own count of the gates.
constexpr int kGateSigmoidLogitAdd = 3;
// LLM_EXPERT_GATING_FUNC_TYPE_SIGMOID, which the files of llama.cpp's bienenelfe1 converter have: its graph adds the
// selection bias to the scores itself and weighs by the sigmoid of the bare scores, so the same routing.
constexpr int64_t kGatingSigmoid = 2;
// Bienenelfe 1.1: the first and the latest keys every token of a sparse layer attends (llama.cpp's
// BIENENELFE_N_SINK and BIENENELFE_N_RECENT, transformers' index_num_sink_tokens and index_num_local_tokens)
constexpr int kSink = 8, kRecent = 128;

// A value a file gives once for the model or once a layer.
int64_t of_layer(const MetaValue& v, int il) {
    if (v.type != MetaType::ARRAY) return (int64_t) v.u;
    if ((size_t) il >= v.items.size()) throw std::runtime_error("a per-layer value of the GGUF ends before its layers");
    return (int64_t) v.items[(size_t) il].u;
}

}  // namespace

void Kolibri1::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_full_ = 0;
    n_swa_ = 0;
    swa_wm_.clear();
}

void Kolibri1::load_geometry() {
    check_tu_abi("kolibri1");
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    auto must = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = find(key);
        need(v != nullptr, key);
        return *v;
    };

    // every layer is a mixture of experts with a shared expert beside them, gated by a sigmoid
    gelu_ = false;
    need(n_moe_ == 0 && n_expert_ > 0 && n_ff_exp_ > 0 && n_ff_shexp_ > 0, "no routed experts");
    const MetaValue* gating = find("expert_gating_func");
    need(gating && ((int64_t) gating->u == kGatingSigmoidLogitAdd || (int64_t) gating->u == kGatingSigmoid),
         "expert_gating_func is neither 5 (sigmoid_logit_add) nor 2 (sigmoid)");
    const MetaValue* shared = find("expert_shared_count");
    need(!shared || (int) shared->u == 1, "expert_shared_count is not 1");
    const MetaValue* wnorm = find("expert_weights_norm");
    need(!wnorm || wnorm->u == 0, "expert_weights_norm is on, which this engine does not run");
    // the gates are not made to sum to one
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;

    // four window layers in five, the fifth of every five the whole sequence so far
    window_ = shape_i("attention.sliding_window");
    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    need(window_ > 0, "bad attention.sliding_window");
    need(n_head_ > 0 && n_head_ <= 256, "bad attention.head_count");
    need(n_kv_ > 0 && n_head_ % n_kv_ == 0, "bad attention.head_count_kv");
    need(head_dim_ > 0 && head_dim_ % 2 == 0 && head_dim_ <= 256, "bad attention.key_length");
    need(shape_i("attention.value_length") == head_dim_, "the attention's keys and values differ in length");
    const MetaValue& pattern = must("attention.sliding_window_pattern");
    swa_.resize((size_t) n_layer_);
    for (int il = 0; il < n_layer_; ++il) swa_[(size_t) il] = of_layer(pattern, il) != 0;
    need(swa_.front(), "the model does not begin with a window layer");
    need(!q8() || (n_kv_ * head_dim_) % 32 == 0, "--kv q8_0 needs n_kv * head_dim to be a multiple of 32");
    if (q8()) {
        const size_t row_bytes = (size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        std::fprintf(stderr, "strata-poly: q8_0 KV cache: %zu bytes a row\n", row_bytes);
    }
    theta_scale_ = std::pow(shape_f("rope.freq_base"), -2.f / (float) head_dim_);

    // Bienenelfe 1.1, by its keys (its first files still name the architecture kolibri1): a dense FFN in the first
    // layers, and sparse attention in the layers without a window
    const MetaValue* lead = find("leading_dense_block_count");
    n_dense_lead_ = lead ? (int) lead->u : 0;
    need(n_dense_lead_ >= 0 && n_dense_lead_ < n_layer_, "bad leading_dense_block_count");
    if (n_dense_lead_ > 0) {
        n_ff_ = shape_i("feed_forward_length");
        need(n_ff_ > 0, "bad feed_forward_length");
    }
    const MetaValue* top = find("attention.indexer.top_k");
    sparse_ = top && top->u > 0;
    indexer_.assign((size_t) n_layer_, 0);
    kv_src_.resize((size_t) n_layer_);
    for (int il = 0; il < n_layer_; ++il) kv_src_[(size_t) il] = il;
    if (!sparse_) return;
    top_k_ = (int) top->u;
    pool_block_ = (int) must("attention.indexer.candidate_block_size").u;
    pool_blocks_ = (int) must("attention.indexer.candidate_top_k_blocks").u;
    const MetaValue& types = must("attention.indexer.types");
    const MetaValue& sources = must("attention.kv_source_map");
    need(top_k_ > 0 && pool_block_ > 0 && pool_blocks_ > 0 && head_dim_ % 16 == 0, "bad sparse attention (attention.indexer.*)");
    bool has_indexer = false;
    for (int il = 0; il < n_layer_; ++il) {
        const bool swa = swa_[(size_t) il] != 0, idx = of_layer(types, il) != 0;
        const int64_t src = of_layer(sources, il);
        // as llama.cpp checks them: a window layer is no indexer and has its own keys; a sparse layer needs an
        // indexer at or before it, and its keys are an earlier sparse layer's own
        const bool ok = swa ? !idx && src == il
                            : (idx || has_indexer) && src >= 0 && src <= il && !swa_[(size_t) src] &&
                                  kv_src_[(size_t) src] == (int) src;
        if (!ok)
            throw std::runtime_error("unsupported model: bad indexer or kv_source_map entry of layer " + std::to_string(il));
        indexer_[(size_t) il] = idx;
        kv_src_[(size_t) il] = (int) src;
        has_indexer |= !swa && idx;
    }
    need(!q8(), "--kv q8_0 is not for Bienenelfe 1.1: its sparse layers attend keys and values rounded to NVFP4, "
                "which the fp16 cache holds as they are");
#if defined(STRATA_GPU_SYCL)
    need(head_dim_ == 128 && pool_block_ == 16, "the sparse attention's kernels take heads of 128 values and blocks of 16 keys");
#else
    need(false, "Bienenelfe 1.1 (Kolibri 1.1): its sparse attention has kernels on the SYCL backend only so far");
#endif
}

void Kolibri1::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a) { return upload(tensor(il, n), blk(il, n), a, 1, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    L.fixed = true;   // the attention's launches read the position on the card when they are recorded
    // only the window layers turn their queries and keys: the full layers have no position at all (RNoPE)
    B.swa = swa_[(size_t) il] != 0;
    B.n_rot = B.swa ? head_dim_ : 0;
    if (!B.swa) ++n_full_;   // the layers whose rows the card's rows hold
    L.attn_norm = f32("attn_norm.weight", n_embd_);
    B.wq = mat("attn_q.weight", n_embd_, (int64_t) n_head_ * head_dim_);
    // Bienenelfe 1.1: a layer without a window is sparse, and may read an earlier layer's keys and values
    B.sparse = sparse_ && !B.swa;
    B.indexer = B.sparse && indexer_[(size_t) il] != 0;
    B.kv_src = kv_src_[(size_t) il];
    B.own_kv = B.kv_src == il;
    if (!B.swa && !B.own_kv) --n_full_;   // no rows of its own
    if (B.own_kv) {
        B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.k_norm = f32("attn_k_norm.weight", head_dim_);
    }
    B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
    B.q_norm = f32("attn_q_norm.weight", head_dim_);
    // the sandwich norm: the attention's own output, before it goes into the residual
    B.post_attn = f32("post_attention_norm.weight", n_embd_);
    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    B.post_ffn = f32("post_ffw_norm.weight", n_embd_);

    if (il < n_dense_lead_) {   // Bienenelfe 1.1's first layers: a dense FFN, no experts
        B.dense = true;
        B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
        B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
        return;
    }
    load_moe(il, true);   // the shared expert beside the routed ones

    const TensorInfo* b = tensor(il, "exp_probs_b.bias");
    if (!b || b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
        throw std::runtime_error(blk(il, "exp_probs_b.bias") + " is " + (b ? shape_of(*b) : "missing") +
                                 ", expected F32 [" + std::to_string(n_expert_) + "]");
    home(*b).payload(*b);
    B.probs_b.assign((size_t) n_expert_, 0.f);
    std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
    B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
}

// The caches: a full layer keeps a row a position, a window layer a ring of the rows a call can read.  Under
// --kv q8_0 a row is its codes and, in a second array, an fp16 scale a 32-value block (store_q8); the rings, one
// block for the whole model as the fp16 ones are, take two arrays for that.
void Kolibri1::alloc_caches() {
#if defined(STRATA_GPU_SYCL)
    fused_ = !opt_.dump && [] {   // STRATA_SYCL_KOLIBRI_FUSED=0: a decoded token's small kernels are launches of their own
        const char* v = std::getenv("STRATA_SYCL_KOLIBRI_FUSED");
        return !(v && v[0] == '0');
    }();
    swiglu_q8_ = fused_;
#endif
    ring_ = std::min(opt_.max_context, window_ + rows_);
    keep_ = std::min(window_, ring_);
    int n_swa = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il)
        if (runs(il) && blocks_[(size_t) il].swa) ++n_swa;
    n_swa_ = n_swa;
    swa_wm_.ensure(std::max<int>({opt_.batch + 1, bound_ + 1, 1}));
    const size_t row = (size_t) n_kv_ * head_dim_;                               // codes, or fp16 values
    const size_t scales = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);  // a q8_0 row's scales
    if (q8()) {
        size_t codes = 0, all_scales = 0;
        for (const Block& B : blocks_)
            if (B.swa) {
                codes += 2 * (size_t) ring_ * row;
                all_scales += 2 * (size_t) ring_ * scales;
            }
        // A window layer's rows are a ring, whatever the sequence's length, and the ring is the sequence's own
        // (seq_buf() reaches it): seq_alloc() gives each sequence its own and records it for the others.
        uint8_t* rc = codes ? (uint8_t*) seq_alloc(codes, "the attention cache") : nullptr;
        uint8_t* rs = all_scales ? (uint8_t*) seq_alloc(all_scales, "the attention cache") : nullptr;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            Block& B = blocks_[(size_t) il];
            if (!runs(il)) continue;
            if (B.swa) {
                B.k_codes = (int8_t*) rc;
                rc += (size_t) ring_ * row;
                B.k_scales = (uint16_t*) rs;
                rs += (size_t) ring_ * scales;
                B.v_codes = (int8_t*) rc;
                rc += (size_t) ring_ * row;
                B.v_scales = (uint16_t*) rs;
                rs += (size_t) ring_ * scales;
            } else {
                B.k_codes = (int8_t*) kv_alloc(row, 1);
                B.k_scales = (uint16_t*) kv_alloc(scales, 1);
                B.v_codes = (int8_t*) kv_alloc(row, 1);
                B.v_scales = (uint16_t*) kv_alloc(scales, 1);
            }
        }
        chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);
        return;
    }
    size_t rings = 0;   // a window layer's rows are a ring, whatever the sequence's length
    for (const Block& B : blocks_)
        if (B.swa) rings += 2 * (size_t) ring_ * n_kv_ * head_dim_;
    uint16_t* kv = rings ? (uint16_t*) seq_alloc(rings * sizeof(uint16_t), "the attention cache") : nullptr;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.swa) {
            B.keys = kv;
            kv += ring_ * row;
            B.vals = kv;
            kv += ring_ * row;
        } else if (B.own_kv) {
            B.keys = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
            B.vals = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
        }
    }
    // Bienenelfe 1.1: the layers that read another's keys and values, and the pool a layer's picks are made from, are
    // on one card.  (A split would need the source layer's new rows and the tokens' pools carried to the next card
    // in every call.)
    for (int il = 0, idx = -1; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!B.sparse) continue;
        if (B.indexer) idx = il;
        if (!runs(il)) continue;
        if (!runs(B.kv_src) || !runs(idx))
            throw std::runtime_error(
                "Bienenelfe 1.1: layer " + std::to_string(il) + " attends the keys of layer " + std::to_string(B.kv_src) +
                " and picks from the pool of layer " + std::to_string(idx) +
                ", which a layer split puts on another card.  Run the model on one card (no --layer-split, one device)");
        if (!B.own_kv) {
            B.keys = blocks_[(size_t) B.kv_src].keys;
            B.vals = blocks_[(size_t) B.kv_src].vals;
        }
    }
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);
    if (sparse_ && !sel_) {
        // a token's pool has a bit a block; the pools of as many tokens as two calls have, by position, so that a
        // call's tokens keep theirs from the indexer layer to the layers after it whatever goes through between
        pool_rows_ = 2 * std::max(rows_, kStageRows);
        pool_words_ = (int) (((int64_t) opt_.max_context / pool_block_ + 31) / 32);
        if (opt_.max_context / pool_block_ > pool_blocks_) {
            pool_ = (uint32_t*) dmalloc((size_t) pool_rows_ * pool_words_ * sizeof(uint32_t), "the indexer's pools");
            blk_ = (float*) dmalloc((size_t) (opt_.max_context / pool_block_) * head_dim_ * sizeof(float), "the indexer's blocks");
        }
        sel_ = (int32_t*) dmalloc((size_t) rows_ * (top_k_ + 1) * sizeof(int32_t), "the sparse attention's picks");
    }
}

// Per-token buffers hold rows_ tokens, row after row.
void Kolibri1::assign_scratch() {
    const size_t n = (size_t) rows_, heads = n * widest(), kv = n * n_kv_ * head_dim_;
    qraw_ = fbuf(heads);
    q_ = fbuf(heads);
    kraw_ = fbuf(kv);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    att_ = fbuf(heads);
    if (sparse_) qr_ = fbuf(heads);
    score_ = fbuf((size_t) chunk_ * n_head_ * opt_.max_context);
    // STRATA_KV_INT8=1 reads the q8_0 cache with attend_int8's dp4a instead of the float q8 readers and the
    // dequantized prompt batch.  Opt-in: it changes the arithmetic (the queries are quantized too).
    if (q8() && !q8c_) {
        const char* e = std::getenv("STRATA_KV_INT8");
        if (e && std::atoi(e) != 0) {
            q8c_ = (int8_t*) dmalloc((size_t) rows_ * n_head_ * head_dim_, "the queries as codes");
            q8d_ = (uint16_t*) dmalloc((size_t) rows_ * n_head_ * (head_dim_ / kQ8_0Values) * sizeof(uint16_t),
                                       "the queries' deltas");
        }
    }
    if (rows_ >= kStageRows && !q8c_) awork_ = fbuf(heads + heads / 2 + 1 + 3 * n * n_head_);  // prompt attention
    if (rows_ >= kStageRows && q8() && !q8c_) {
        // the keys and values a q8 prompt batch dequantizes, side by side; work_halves_ halves each
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
}

int Kolibri1::widest() const { return std::max({n_head_ * head_dim_, n_ff_exp_, n_ff_shexp_, 256}); }

// The recordings of a full layer's head are numbered by the rows they are sized for; a window layer's never reads
// more than its window.
int Kolibri1::head_key(int il, int n) const { return blocks_[(size_t) il].swa ? 0 : room_key(n); }

// A sequence's rows are the full layers': a window layer's are part of its state (save_layer()).  Under --kv q8_0
// a row is its codes and, in a second array, a scale every 32 of them; the two are saved one after the other, as
// the layer's other side is.
size_t Kolibri1::card_row_bytes() const {
    if (q8()) {
        const size_t codes = (size_t) n_kv_ * head_dim_,
                     scales = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        return (size_t) n_full_ * 2 * (codes + scales);
    }
    return (size_t) n_full_ * 2 * n_kv_ * head_dim_ * sizeof(uint16_t);
}

void Kolibri1::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (q8()) {
        // q8_0: a layer writes its keys' codes and scales, then the values', so that a load can walk the same runs
        // back.  card_row_bytes() sums to n_full_ * 2 * (codes + scales) a row.
        const size_t crow = (size_t) n_kv_ * head_dim_,
                     srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow;
        const size_t n_c = (size_t) n * crow, n_s = (size_t) n * srow;
        for (const Block& B : blocks_) {
            if (B.swa || !B.k_codes || n == 0) continue;   // a window layer's rows are its state, another's card's
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_codes + at_c, n_c, cudaMemcpyDeviceToHost), "save rows");
            dst += n_c;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_codes + at_c, n_c, cudaMemcpyDeviceToHost), "save rows");
            dst += n_c;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows");
            dst += n_s;
        }
        return;
    }
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), bytes = (size_t) n * row;
    for (const Block& B : blocks_) {
        if (B.swa || !B.keys || !B.own_kv || bytes == 0) continue;   // a window layer's rows are its state, another's card's
        for (const uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy(dst, (const uint8_t*) cache + (size_t) first * row, bytes, cudaMemcpyDeviceToHost),
               "save rows");
            dst += bytes;
        }
    }
}

void Kolibri1::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (q8()) {
        // q8_0: mirror save_card_rows run for run, advancing by each run's own saved size (count * row) so
        // multi-layer blobs line up; the rows wanted start `first - from` rows into the run.
        const size_t crow = (size_t) n_kv_ * head_dim_,
                     srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow;
        const size_t n_c = (size_t) n * crow, n_s = (size_t) n * srow;
        const size_t sk_c = (size_t) (first - from) * crow, sk_s = (size_t) (first - from) * srow;
        const size_t all_c = (size_t) count * crow, all_s = (size_t) count * srow;
        for (const Block& B : blocks_) {
            if (B.swa || !B.k_codes || n == 0) continue;   // as save_card_rows() skips them
            ck(cudaMemcpy((uint8_t*) B.k_codes + at_c, src + sk_c, n_c, cudaMemcpyHostToDevice), "load rows");
            src += all_c;
            ck(cudaMemcpy((uint8_t*) B.k_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
            ck(cudaMemcpy((uint8_t*) B.v_codes + at_c, src + sk_c, n_c, cudaMemcpyHostToDevice), "load rows");
            src += all_c;
            ck(cudaMemcpy((uint8_t*) B.v_scales + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice), "load rows");
            src += all_s;
        }
        return;
    }
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), bytes = (size_t) n * row;
    for (const Block& B : blocks_) {
        if (B.swa || !B.keys || !B.own_kv || bytes == 0) continue;   // as save_card_rows() skips them
        for (uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy((uint8_t*) cache + (size_t) first * row, src + (size_t) (first - from) * row, bytes,
                          cudaMemcpyHostToDevice),
               "load rows");
            src += (size_t) count * row;
        }
    }
}

// The last keep_ positions before `pos` as runs of a ring's rows: f(the run's place among the keep_, its first ring
// row, its rows).  A position before the sequence's start has no run.
template <class F>
void Kolibri1::window_runs(int64_t pos, F&& f) const {
    for (int64_t p = std::max<int64_t>(0, pos - keep_); p < pos;) {
        const int64_t at = p % ring_, m = std::min<int64_t>(pos - p, ring_ - at);
        f((size_t) (p - (pos - keep_)), (size_t) at, (size_t) m);
        p += m;
    }
}

// What a window layer has of the sequence: the rows the next token attends.  Under --kv q8_0 a row is its codes
// plus a scale every 32 of them, in two arrays, so one layer's part is the codes and the scales one after the other
// on each side.
size_t Kolibri1::extra_bytes() const {
    const size_t codes = (size_t) n_kv_ * head_dim_,
                 scales = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    size_t b = 0;
    for (const Block& B : blocks_)
        if (B.swa) b += 2 * (size_t) keep_ * (q8() ? codes + scales : codes * sizeof(uint16_t));
    return b;
}

void Kolibri1::save_ring(const Block& B, int64_t pos, uint8_t*& dst) {
    const size_t codes = (size_t) n_kv_ * head_dim_,
                 scales = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const auto copy_ring = [&](const uint8_t* cache, size_t row) {
        std::memset(dst, 0, (size_t) keep_ * row);   // the places of positions before the sequence's start
        window_runs(pos, [&](size_t slot, size_t at, size_t m) {
            ck(cudaMemcpyAsync(dst + slot * row, cache + at * row, m * row, cudaMemcpyDeviceToHost, cs(st_)),
               "save state");
        });
        dst += (size_t) keep_ * row;
    };
    if (q8()) {
        copy_ring((const uint8_t*) B.k_codes, codes);
        copy_ring((const uint8_t*) B.k_scales, scales);
        copy_ring((const uint8_t*) B.v_codes, codes);
        copy_ring((const uint8_t*) B.v_scales, scales);
        return;
    }
    copy_ring((const uint8_t*) B.keys, codes * sizeof(uint16_t));
    copy_ring((const uint8_t*) B.vals, codes * sizeof(uint16_t));
}

// A window layer's rows, which are no recurrent state here, so straight in, after the window layers before it.
void Kolibri1::save_layer(int il, int64_t pos, uint8_t* dst) {
    if (!blocks_[(size_t) il].swa) return;
    const size_t codes = (size_t) n_kv_ * head_dim_,
                 scales = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t part = 2 * (size_t) keep_ * (q8() ? codes + scales : codes * sizeof(uint16_t));
    for (int j = 0; j < il; ++j)
        if (blocks_[(size_t) j].swa) dst += part;
    save_ring(blocks_[(size_t) il], pos, dst);
}

// The window layers' rows alone, as restore_extra_only() / load_extra() read them back: what burst_window() saves
// before a burst and puts back when not all guesses are accepted.
void Kolibri1::save_extra_only(uint8_t* dst) {
    if (!dst || n_swa_ <= 0 || keep_ <= 0) return;
    for (const Block& B : blocks_)
        if (B.swa) save_ring(B, pos_, dst);
    ck(cudaStreamSynchronize(cs(st_)), "save state");
}

bool Kolibri1::burst_needs_extra(int t) const {
    return extra_bytes() > 0 && swa_burst_needs_extra(pos_, t, ring_, keep_);
}

int64_t Kolibri1::live_trim_floor() const {
    int64_t local = INT64_MAX;
    if (state_n_ == 0 && !draft_) {
        local = (ring_ <= 0 || n_swa_ <= 0) ? (card_state_bytes() == 0 ? 0 : INT64_MAX)
                                            : swa_wm_.floor(bound_, keep_);
    }
    return next_ ? std::max(local, next_->live_trim_floor()) : local;
}

void Kolibri1::on_reset() { swa_wm_.reset(bound_); }

void Kolibri1::on_copy_seq(int from, int to) { swa_wm_.copy(to, from); }

void Kolibri1::on_seq_write(int seq, int64_t end_pos) {
    if (n_swa_ > 0) swa_wm_.note_write(seq, end_pos, ring_);
}

void Kolibri1::restore_extra_only(const uint8_t* src, int64_t pos) {
    if (!src) return;
    const size_t codes = (size_t) n_kv_ * head_dim_,
                 scales = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    bool copied = false;
    const auto load_ring = [&](uint8_t* cache, size_t row) {
        window_runs(pos, [&](size_t slot, size_t at, size_t m) {
            h2d(cache + at * row, src + slot * row, m * row);
            copied = true;
        });
        src += (size_t) keep_ * row;
    };
    for (const Block& B : blocks_) {
        if (!B.swa) continue;
        if (q8()) {
            load_ring((uint8_t*) B.k_codes, codes);
            load_ring((uint8_t*) B.k_scales, scales);
            load_ring((uint8_t*) B.v_codes, codes);
            load_ring((uint8_t*) B.v_scales, scales);
            continue;
        }
        load_ring((uint8_t*) B.keys, codes * sizeof(uint16_t));
        load_ring((uint8_t*) B.vals, codes * sizeof(uint16_t));
    }
    if (copied) sync_st("load state");
}

void Kolibri1::load_extra(const uint8_t* src, int64_t pos) {
    if (!src) {
        if (ring_ <= 0 || n_swa_ <= 0) return;
        if (pos > pos_) throw std::logic_error("load_state: live rewind position exceeds current pos()");
        if (pos < live_trim_floor())
            throw std::logic_error("load_state: live rewind position is below live_trim_floor()");
        return;
    }
    restore_extra_only(src, pos);
    if (ring_ > 0 && n_swa_ > 0) swa_wm_.note_load(bound_, pos, keep_);
}

// n tokens' rows from position `pos` into a layer's cache.  A ring's rows may end and go on from its start.  A
// recorded launch stores them from the position at_ holds when it runs.
void Kolibri1::store(const float* x, uint16_t* cache, const Block& B, int64_t pos, int n) {
    const int width = n_kv_ * head_dim_;
    if (recording_) return store_f16_at(x, cache, width, at_, n, B.swa ? ring_ : 0, st_);
    if (!B.swa) return store_f16(x, cache, width, pos, n, st_);
    const int at = (int) (pos % ring_), head = std::min(n, ring_ - at);
    store_f16(x, cache, width, at, head, st_);
    if (head < n) store_f16(x + (size_t) head * width, cache, width, 0, n - head, st_);
}

// The same for a --kv q8_0 cache: the tokens' rows as codes and scales (store_q8).  A ring's rows may end and go
// on from its start, and a recorded launch stores them from the position at_ holds when it runs.
void Kolibri1::store_q8(const float* x, int8_t* codes, uint16_t* scales, const Block& B, int64_t pos, int n) {
    const int width = n_kv_ * head_dim_;
    if (recording_) return store_q8_at(x, codes, scales, width, at_, n, B.swa ? ring_ : 0, st_);
    if (!B.swa) return strata::poly::store_q8(x, codes, scales, width, pos, n, st_);
    const int at = (int) (pos % ring_), head = std::min(n, ring_ - at);
    strata::poly::store_q8(x, codes, scales, width, at, head, st_);
    if (head < n) strata::poly::store_q8(x + (size_t) head * width, codes, scales, width, 0, n - head, st_);
}

// Queries and keys are normed a head and, in a window layer, turned by the position; the values are normed
// without weights and go as they come.
void Kolibri1::attn(Block& B, int64_t pos, int n, const void* xq_in, bool xq_is_half) {
    if (rows_of_) return attn_rows(B, n, xq_in, xq_is_half);   // step(): every row in its own sequence
    const float scale = 1.f / std::sqrt((float) head_dim_);   // llama.cpp's kq_scale
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    const long long* rot = at ? at + 1 : nullptr;   // and the turn each of them is given, read there too
    bool stored = false;
#if defined(STRATA_GPU_SYCL)
    if (fused_ && at && !q8() && !xq_is_half && n < kStageRows && !B.sparse) {
        SameX same(*this);
        lin_same_x({{&B.wq, qraw_}, {&B.wk, kraw_}, {&B.wv, v_}}, xn_, n, xq_in);
        attn_norm_store(qraw_, fp(B.q_norm), q_, kraw_, fp(B.k_norm), B.keys, v_, B.vals, head_dim_, n_head_, n_kv_, B.n_rot,
                        theta_scale_, n, rms_eps_, at, B.swa ? ring_ : 0, st_);
        stored = true;
    }
#endif
    if (!stored) {
        SameX same(*this);
        if (xq_is_half) lin_half(B.wq, xn_, qraw_, n, xq_in);
        else lin(B.wq, xn_, qraw_, n, xq_in);
        head_norm_rope(qraw_, head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, B.n_rot, theta_scale_, pos, n, rms_eps_,
                       st_, nullptr, nullptr, 1, rot);
        if (B.own_kv) {
        if (xq_is_half) lin_half(B.wk, xn_, kraw_, n, xq_in);
        else lin(B.wk, xn_, kraw_, n, xq_in);
        head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, B.n_rot, theta_scale_, pos, n, rms_eps_, st_,
                       nullptr, nullptr, 1, rot);
        if (xq_is_half) lin_half(B.wv, xn_, v_, n, xq_in);
        else lin(B.wv, xn_, v_, n, xq_in);   // the values are not normed: the full layers have no position, and their queries
                                             // and keys have no turn there either (n_rot is 0)
        }
    }
    if (B.sparse) return attn_sparse(B, pos, n, at);
    const bool is_q8 = q8();
    if (stored) {
    } else if (is_q8) {
        store_q8(k_, B.k_codes, B.k_scales, B, pos, n);
        store_q8(v_, B.v_codes, B.v_scales, B, pos, n);
    } else {
        store(k_, B.keys, B, pos, n);
        store(v_, B.vals, B, pos, n);
    }
    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    const Kvq8 kq = is_q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{},
                vq = is_q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{};
    // a prompt batch through cuBLAS; a few tokens with the kernels that give a token the same bits in any company
    if (is_q8 && q8c_) {
        attend_int8(q_, KvInt8{q8c_, q8d_}, KvInt8{B.k_codes, B.k_scales}, KvInt8{B.v_codes, B.v_scales}, pos, n,
                    score_, chunk_, att_, head_dim_, n_head_, n_kv_, scale, st_, window, ring, false, at,
                    !at ? 0 : B.swa ? std::min(window_ + n - 1, opt_.max_context) : room(n));
    } else if (n >= kStageRows) {
        // the fp16 path reads the caches where they lie; under q8 each block of K and V the products read is
        // dequantized into q8w_ (kwork then vwork)
        uint16_t* kw = is_q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = is_q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_,
                     (size_t) chunk_ * n_head_ * opt_.max_context, awork_, att_, head_dim_, n_head_, n_kv_, scale, st_,
                     window, ring, false, kq, vq, kw, vw, is_q8 ? work_halves_ : 0);
    } else {
        attend(q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_,
               n_kv_, scale, st_, window, ring, false, at,
               !at ? 0 : B.swa ? std::min(window_ + n - 1, opt_.max_context) : room(n), /*score_floats*/ 0, kq, vq, nullptr, score_room());
    }
    lin(B.wo, att_, ao_, n);
}

// step()'s rows, each of its own sequence and past its pictures: the products for all of them at once, and a row at
// a time the turn (it takes one position and counts on from it), the stored keys and values and the attention, in
// the row's sequence.
void Kolibri1::attn_rows(Block& B, int n, const void* xq_in, bool xq_is_half) {
    const float scale = 1.f / std::sqrt((float) head_dim_);
    {
        SameX same(*this);
        if (xq_is_half) lin_half(B.wq, xn_, qraw_, n, xq_in);
        else lin(B.wq, xn_, qraw_, n, xq_in);
        if (B.own_kv) {
        if (xq_is_half) lin_half(B.wk, xn_, kraw_, n, xq_in);
        else lin(B.wk, xn_, kraw_, n, xq_in);
        if (xq_is_half) lin_half(B.wv, xn_, v_, n, xq_in);
        else lin(B.wv, xn_, v_, n, xq_in);
        }
    }
    const size_t hq = (size_t) n_head_ * head_dim_, kv = (size_t) n_kv_ * head_dim_;
    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    const bool is_q8 = q8();
    for (int i = 0; i < n; ++i) {
        const Row& r = rows_of_[i];
        const long long* ai = at_ + 2 * i;
        head_norm_rope(qraw_ + i * hq, head_dim_, fp(B.q_norm), q_ + i * hq, head_dim_, n_head_, B.n_rot, theta_scale_, 0,
                       1, rms_eps_, st_, nullptr, nullptr, 1, ai + 1);
        if (B.sparse) {
            attn_sparse_row(B, i);
            continue;
        }
        head_norm_rope(kraw_ + i * kv, head_dim_, fp(B.k_norm), k_ + i * kv, head_dim_, n_kv_, B.n_rot, theta_scale_, 0,
                       1, rms_eps_, st_, nullptr, nullptr, 1, ai + 1);
        Kvq8 kq{}, vq{};
        uint16_t* kc = nullptr;
        uint16_t* vc = nullptr;
        if (is_q8) {
            kq = {(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales)};
            vq = {(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales)};
            store_q8_at(k_ + i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, ai, 1, ring, st_);
            store_q8_at(v_ + i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, ai, 1, ring, st_);
        } else {
            kc = (uint16_t*) seq_buf(r.seq, B.keys);
            vc = (uint16_t*) seq_buf(r.seq, B.vals);
            store_f16_at(k_ + i * kv, kc, (int) kv, ai, 1, ring, st_);
            store_f16_at(v_ + i * kv, vc, (int) kv, ai, 1, ring, st_);
        }
        const int64_t keep = pos_;
        pos_ = r.pos;   // room(1) sizes the launch for the row's own place in its sequence
        const int sized = B.swa ? std::min(window_, opt_.max_context) : room(1);
        pos_ = keep;
        if (is_q8 && q8c_)
            attend_int8(q_ + i * hq, KvInt8{q8c_, q8d_}, KvInt8{kq.codes, kq.scales}, KvInt8{vq.codes, vq.scales},
                        r.pos, 1, score_, chunk_, att_ + i * hq, head_dim_, n_head_, n_kv_, scale, st_, window, ring,
                        false, ai, sized);
        else
            attend(q_ + i * hq, kc, vc, r.pos, 1, score_, chunk_, att_ + i * hq, head_dim_, n_head_, n_kv_, scale, st_,
                   window, ring, false, ai, sized, 0, kq, vq, nullptr, score_room());
    }
    lin(B.wo, att_, ao_, n);
}

// Bienenelfe 1.1's sparse attention of n tokens from position pos, their normed queries in q_ and, in a layer with its
// own, their normed keys in k_ and their values in v_.  The keys and values go into the cache rounded to NVFP4.  A
// token that sees no more keys than it may attend (sink, picks and recent) attends them all, which is the causal
// attention; so a call's tokens are dense first and sparse after, as their positions are, and a recorded launch is
// one or the other by the rows it is sized for.
void Kolibri1::attn_sparse(Block& B, int64_t pos, int n, const long long* at) {
#if defined(STRATA_GPU_SYCL)
    const float scale = 1.f / std::sqrt((float) head_dim_);
    const size_t hq = (size_t) n_head_ * head_dim_, kv = (size_t) n_kv_ * head_dim_;
    if (B.own_kv) {
        nvfp4_round(k_, k_, (size_t) n * kv, st_);
        nvfp4_round(v_, v_, (size_t) n * kv, st_);
        store(k_, B.keys, B, pos, n);
        store(v_, B.vals, B, pos, n);
    }
    const int budget = kSink + top_k_ + kRecent, sized = at ? room(n) : 0;
    const int dense = at ? (sized <= budget ? n : 0) : (int) std::clamp<int64_t>(budget - pos, 0, n);
    if (dense >= kStageRows) {
        attend_batch(blas_, q_, B.keys, B.vals, pos, dense, score_, (size_t) chunk_ * n_head_ * opt_.max_context, awork_,
                     att_, head_dim_, n_head_, n_kv_, scale, st_);
    } else if (dense > 0) {
        attend(q_, B.keys, B.vals, pos, dense, score_, chunk_, att_, head_dim_, n_head_, n_kv_, scale, st_, 0, 0, false, at,
               sized, 0, Kvq8{}, Kvq8{}, nullptr, score_room());
    }
    if (dense < n) {
        const int m = n - dense;
        const float* q = q_ + (size_t) dense * hq;
        BieShape s;
        s.dim = head_dim_, s.n_head = n_head_, s.kv_heads = n_kv_, s.n_route = n_head_ / n_kv_;
        s.top_k = top_k_, s.sink = kSink, s.recent = kRecent, s.block = pool_block_, s.pool_blocks = pool_blocks_;
        const BieRows all{pos + dense, m, at, sized};
        const size_t score_floats = (size_t) chunk_ * n_head_ * opt_.max_context;
        const int64_t keys = at ? sized : pos + n;
        // a batch's pieces leave room for oneMKL's products, as long as a piece is a batch still
        int piece = (int) std::min<size_t>((size_t) m, score_floats / (size_t) keys);
        if (piece < 1 || (at && piece < m)) throw std::logic_error("Bienenelfe 1.1: no room for a token's routing scores");
        if (!at && m >= kStageRows)
            piece = std::max(std::min(piece, kStageRows), (int) std::min<size_t>((size_t) m, score_floats / ((size_t) keys * bie_select_floats(s))));
        nvfp4_round(q, qr_, (size_t) m * hq, st_);
        // the pool of a token that sees more whole blocks than a pool holds, set by the indexer layers
        const bool pooled = keys / pool_block_ > pool_blocks_;
        if (pooled && B.indexer) bie_block_keys(B.keys, blk_, s, all, st_);
        const int stride = top_k_ + 1;
        for (int first = 0, c = 0; first < m; first += c) {
            c = std::min(piece, m - first);
            const BieRows r{pos + dense + first, c, at, sized};
            if (pooled && B.indexer)
                bie_pool(qr_ + (size_t) first * hq, blk_, pool_, pool_rows_, pool_words_, -1, score_, s, r, st_);
            bie_select(qr_ + (size_t) first * hq, B.keys, pooled ? pool_ : nullptr, pool_rows_, pool_words_, -1, score_,
                       score_floats, sel_ + (size_t) first * stride, stride, s, r, st_);
        }
        bie_attend(q, B.keys, B.vals, sel_, stride, att_ + (size_t) dense * hq, scale, s, all, st_);
    }
    lin(B.wo, att_, ao_, n);
#else
    (void) B, (void) pos, (void) n, (void) at;
    throw std::logic_error("Bienenelfe 1.1's sparse attention has no kernels on this backend");
#endif
}

// The same for row i of step()'s rows, in the row's own sequence: its query is normed, its key and value are not yet.
void Kolibri1::attn_sparse_row(Block& B, int i) {
#if defined(STRATA_GPU_SYCL)
    const float scale = 1.f / std::sqrt((float) head_dim_);
    const size_t hq = (size_t) n_head_ * head_dim_, kv = (size_t) n_kv_ * head_dim_;
    const Row& r = rows_of_[i];
    const long long* ai = at_ + 2 * i;
    uint16_t* kc = (uint16_t*) seq_buf(r.seq, B.keys);
    uint16_t* vc = (uint16_t*) seq_buf(r.seq, B.vals);
    if (B.own_kv) {
        head_norm_rope(kraw_ + i * kv, head_dim_, fp(B.k_norm), k_ + i * kv, head_dim_, n_kv_, 0, theta_scale_, 0, 1, rms_eps_,
                       st_, nullptr, nullptr, 1, ai + 1);
        nvfp4_round(k_ + i * kv, k_ + i * kv, kv, st_);
        nvfp4_round(v_ + i * kv, v_ + i * kv, kv, st_);
        store_f16_at(k_ + i * kv, kc, (int) kv, ai, 1, 0, st_);
        store_f16_at(v_ + i * kv, vc, (int) kv, ai, 1, 0, st_);
    }
    const int64_t keep = pos_;
    pos_ = r.pos;   // room(1) sizes the launch for the row's own place in its sequence
    const int sized = room(1);
    pos_ = keep;
    if (sized <= kSink + top_k_ + kRecent) {
        attend(q_ + i * hq, kc, vc, r.pos, 1, score_, chunk_, att_ + i * hq, head_dim_, n_head_, n_kv_, scale, st_, 0, 0, false,
               ai, sized, 0, Kvq8{}, Kvq8{}, nullptr, score_room());
        return;
    }
    BieShape s;
    s.dim = head_dim_, s.n_head = n_head_, s.kv_heads = n_kv_, s.n_route = n_head_ / n_kv_;
    s.top_k = top_k_, s.sink = kSink, s.recent = kRecent, s.block = pool_block_, s.pool_blocks = pool_blocks_;
    const BieRows one{r.pos, 1, ai, sized};
    const size_t score_floats = (size_t) chunk_ * n_head_ * opt_.max_context;
    nvfp4_round(q_ + i * hq, qr_ + i * hq, hq, st_);
    const bool pooled = sized / pool_block_ > pool_blocks_;
    const int stride = top_k_ + 1;
    if (pooled && B.indexer) {
        bie_block_keys(kc, blk_, s, one, st_);
        bie_pool(qr_ + i * hq, blk_, pool_, pool_rows_, pool_words_, i, score_, s, one, st_);
    }
    bie_select(qr_ + i * hq, kc, pooled ? pool_ : nullptr, pool_rows_, pool_words_, i, score_, score_floats,
               sel_ + (size_t) i * stride, stride, s, one, st_);
    bie_attend(q_ + i * hq, kc, vc, sel_ + (size_t) i * stride, stride, att_ + i * hq, scale, s, one, st_);
#else
    (void) B, (void) i;
    throw std::logic_error("Bienenelfe 1.1's sparse attention has no kernels on this backend");
#endif
}

// The rest of a layer with a dense FFN (Bienenelfe 1.1's first layers): the attention's output normed into the
// residual, the FFN of the residual's norm, and its output normed into the residual.
void Kolibri1::dense_tail(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    rms_norm(ao_, fp(B.post_attn), cur_, n_embd_, n, rms_eps_, st_);
    dbg("attn", il, cur_, n_embd_);
    bool half = false;
    const void* const xq = norm_proj_in(r_, cur_, fp(L.ffn_norm), xn_, xq_, half, n);
    dbg("ffn_in", il, xn_, n_embd_);
    dense_ffn_fused(B.ffn_gate, B.ffn_up, B.ffn_down, xn_, n >= kStageRows ? nullptr : xq, half, fo_, n, /*gelu=*/false,
                    INFINITY);
    dbg("ffn", il, fo_, n_embd_);
    rms_norm(fo_, fp(B.post_ffn), cur_, n_embd_, n, rms_eps_, st_);
    axpy(cur_, 1.f, r_, n * n_embd_, true, st_);
}

// A layer from its input to its router's copy.  A norm and its quantization are one launch, and so are the
// attention's sum into the residual and the next norm.  A prompt batch's MoE (moe_rows) does its own routing.
void Kolibri1::layer_head(Layer& L, int il, int n) {
    {
        SameX same(*this);
        bool attn_half = false;
        const void* const attn_xq = norm_proj_in(r_, nullptr, fp(L.attn_norm), xn_, xq_, attn_half, n);
        dbg("attn_in", il, xn_, n_embd_);
        attn(blocks_[(size_t) il], pos_, n, attn_xq, attn_half);
    }
    if (blocks_[(size_t) il].dense) return dense_tail(L, il, n);
#if defined(STRATA_GPU_SYCL)
    if (fused_ && !batched(L, n)) {
        hip_xn_f16_rows_ = 0;
        norm_add_norm_q8(ao_, fp(blocks_[(size_t) il].post_attn), r_, fp(L.ffn_norm), xn_, xq_, cur_, n_embd_, n, rms_eps_, st_);
        moe_router(L, n);
        return;
    }
#endif
    rms_norm(ao_, fp(blocks_[(size_t) il].post_attn), cur_, n_embd_, n, rms_eps_, st_);
    dbg("attn", il, cur_, n_embd_);
    // the sandwich norm the attention's output has joined the residual under
    if (batched(L, n)) {
#if defined(STRATA_GPU_METAL)
        if (n >= kStageRows && !in_step_ && !opt_.dump && mmq_ != nullptr && mm_rows_active(n_embd_) &&
            (n_embd_ % 32) == 0) {
            hip_xn_f16_rows_ = 0;
            kernels::native_add_rms_norm_q8_1(r_, cur_, fp(L.ffn_norm), xn_, nullptr, n_embd_, n, rms_eps_,
                                              sum_threads(n_embd_), st_);
        } else
#endif
        {
            bool ffn_half = false;
            (void) norm_proj_in(r_, cur_, fp(L.ffn_norm), xn_, xq_, ffn_half, n);
        }
        dbg("ffn_in", il, xn_, n_embd_);
    } else {
        hip_xn_f16_rows_ = 0;
        kernels::native_add_rms_norm_q8_1(r_, cur_, fp(L.ffn_norm), xn_, xq_, n_embd_, n, rms_eps_,
                                          sum_threads(n_embd_), st_);
        dbg("ffn_in", il, xn_, n_embd_);
        moe_router(L, n);
    }
}

// The shared expert's output and the routed experts' sum, normed, go into the residual.
void Kolibri1::layer_tail(Layer&, int il, int n) {
#if defined(STRATA_GPU_SYCL)
    if (moe_left_) {   // moe_sum_later(): the experts' sum is still to come
        moe_left_ = false;
        if (moe_left_scale_) expert_weights(d_wts_, moe_left_scale_, d_ids_, n * n_used_, st_);
        moe_left_scale_ = nullptr;
        moe_sum_norm_add(d_, d_wts_, fo_, fp(blocks_[(size_t) il].post_ffn), r_, cur_, n_embd_, n_used_, n, rms_eps_, st_);
        return;
    }
#endif
    rms_norm(fo_, fp(blocks_[(size_t) il].post_ffn), cur_, n_embd_, n, rms_eps_, st_);
    axpy(cur_, 1.f, r_, n * n_embd_, true, st_);
}

void Kolibri1::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

// The shared expert: ungated, beside the routed ones, and its output is where their sum starts.
void Kolibri1::moe_shared(const Layer& L, int il, int n) {
    const void* const xq_in = n >= kStageRows ? nullptr : xq_;
    dense_ffn_fused(L.sh_gate, L.sh_up, L.sh_down, xn_, xq_in, false, fo_, n, /*gelu=*/false,
                    clamp_shexp_[(size_t) il]);
}

// What ggml's MoE graph does for this model: the n_used largest of the scores and the selection bias are picked,
// and a picked expert's weight is the sigmoid of its own score, which the weights of a token are not made to sum
// to one.  One pass keeps the picks in order as they come: a score is read once, and the sigmoids are six, where
// picking each of them out of all is six passes and a sigmoid for every expert.  A tie goes to the lower expert,
// as a scan from the lowest does.
void Kolibri1::route(int il, const float* logits, int32_t, int* ids, float* w, float* tmp) const {
    const std::vector<float>& bias = blocks_[(size_t) il].probs_b;
    float* pick = tmp + n_expert_;
    for (int e = 0; e < n_expert_; ++e) pick[e] = logits[e] + bias[(size_t) e];   // the pick is on the bare score, not on the gate
    int have = 0;
    for (int e = 0; e < n_expert_; ++e) {
        if (have == n_used_ && !(pick[e] > w[n_used_ - 1])) continue;
        int j = have;
        while (j > 0 && w[j - 1] < pick[e]) --j;   // after the ones it does not beat, an equal one included
        for (int t = have < n_used_ ? have : n_used_ - 1; t > j; --t) {
            w[t] = w[t - 1];
            ids[t] = ids[t - 1];
        }
        w[j] = pick[e];
        ids[j] = e;
        if (have < n_used_) ++have;
    }
    for (int k = 0; k < n_used_; ++k) w[k] = 1.f / (1.f + std::exp(-logits[ids[k]]));
}

bool Kolibri1::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
    route_rows_card(n, kGateSigmoidLogitAdd, 1.f, fp(B.probs_b_dev), nullptr,
                    /*norm*/ false, /*w_scale*/ 0.f, ids, w);
    return true;
}

}  // namespace strata::poly
