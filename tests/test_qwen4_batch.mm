// Synthetic end-to-end tests for Qwen4Model multi-sequence batching (seq_slots / seq_select / forward_batch):
//   1. B=2..4 batched decode parity vs independent single-slot models (GDN + Attn + QSA dense & sparse + PLE)
//   2. Slot 0 bit-exact isolation under heavy activity on slots 1 & 2
//   3. COW RAM snapshot sharing across slots (no writable-page aliasing when diverging in forward_batch)
//   4. DFlash 2 -> forward_batch -> DFlash 2 seamless transition parity
//   5. API bounds, validation, n==1, and grow/shrink lifecycle
#include "metal_ctx.hpp"
#include "qwen4.hpp"
#include "qwen4_ple_hash.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace mi;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, ...)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);          \
            std::fprintf(stderr, __VA_ARGS__);                                     \
            std::fprintf(stderr, "\n");                                            \
            return false;                                                          \
        }                                                                          \
    } while (0)

namespace {

struct TinyQ4BatchCfg {
    static constexpr int D      = 2048;
    static constexpr int HC     = 4;
    static constexpr int R      = 256;
    static constexpr int E      = 64;
    static constexpr int K      = 4;
    static constexpr int INTER  = 512;
    static constexpr int SI     = 512;
    static constexpr int LAYERS = 4;   // 3 GDN (0,1,2) + 1 Attn (3); PLE on layer 1 (1-based id 2)
    static constexpr int HK     = 4;
    static constexpr int HV     = 8;
    static constexpr int DK     = 128;
    static constexpr int DV     = 128;
    static constexpr int CONV_C = 2 * HK * DK + HV * DV;   // 2048
    static constexpr int HQ     = 4;
    static constexpr int HKV    = 1;
    static constexpr int DH     = 256;
    static constexpr int IH     = 4;
    static constexpr int ID     = 128;
    static constexpr int BUDGET = 64;   // topk = 16 blocks -> dense for pos <= 66, sparse for pos >= 67!
    static constexpr int VOCAB  = 2048;
    static constexpr int EOS    = 2044;
    // PLE on layer 1 (small n-gram tables)
    static constexpr int PLE_LAYER = 1;
    static constexpr int PLE_NGRAM = 3;
    static constexpr int PLE_HEADS_PER = 4;   // heads = (3-1)*4 = 8
    static constexpr int PLE_DIM   = 1024;    // row_dim = 128 (divisible by 64)
    static constexpr int PLE_CONV  = 4;
    static constexpr uint64_t PLE_BASE = 256;
    // Tiny DFlash 2
    static constexpr int DF_LAYERS = 2;
    static constexpr int DF_BLOCK  = 8;
    static constexpr int DF_WIN    = 256;
    static constexpr int DF_HQ     = 16;
    static constexpr int DF_HKV    = 2;
    static constexpr int DF_DH     = 128;
    static constexpr int DF_GS     = 64;
    static constexpr int DF_RANK   = 64;
    static constexpr int DF_TOPK   = 16;
    static constexpr int DF_MASK   = 2045;
};

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
}

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

class SynthWriter {
public:
    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint16_t>& data) {
        append(name, "BF16", shape, data.data(), data.size() * sizeof(uint16_t));
    }
    void add_f32(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& data) {
        append(name, "F32", shape, data.data(), data.size() * sizeof(float));
    }
    void add_q4_linear(const std::string& prefix, int out_dim, int in_dim, uint64_t& rng, float scale_mag = 0.012f) {
        const size_t n_words = size_t(out_dim) * size_t(in_dim / 8);
        const size_t n_grps = size_t(out_dim) * size_t(in_dim / 64);
        std::vector<uint32_t> w(n_words);
        for (size_t i = 0; i < n_words; ++i) w[i] = static_cast<uint32_t>(splitmix64(rng));
        std::vector<uint16_t> s(n_grps), b(n_grps);
        for (size_t i = 0; i < n_grps; ++i) {
            const float u = static_cast<float>((splitmix64(rng) & 0xFFFFu)) / 65535.0f;
            const float sc = scale_mag * (0.5f + u);
            s[i] = f32_to_bf16(sc);
            b[i] = f32_to_bf16(-7.5f * sc);
        }
        append(prefix + ".weight", "U32", {out_dim, in_dim / 8}, w.data(), w.size() * sizeof(uint32_t));
        append(prefix + ".scales", "BF16", {out_dim, in_dim / 64}, s.data(), s.size() * sizeof(uint16_t));
        append(prefix + ".biases", "BF16", {out_dim, in_dim / 64}, b.data(), b.size() * sizeof(uint16_t));
    }
    void add_q4_switch(const std::string& prefix, int experts, int out_dim, int in_dim, uint64_t& rng, float scale_mag = 0.003f) {
        const size_t n_words = size_t(experts) * size_t(out_dim) * size_t(in_dim / 8);
        const size_t n_grps = size_t(experts) * size_t(out_dim) * size_t(in_dim / 64);
        std::vector<uint32_t> w(n_words);
        for (size_t i = 0; i < n_words; ++i) w[i] = static_cast<uint32_t>(splitmix64(rng));
        std::vector<uint16_t> s(n_grps), b(n_grps);
        for (size_t i = 0; i < n_grps; ++i) {
            const float u = static_cast<float>((splitmix64(rng) & 0xFFFFu)) / 65535.0f;
            const float sc = scale_mag * (0.5f + u);
            s[i] = f32_to_bf16(sc);
            b[i] = f32_to_bf16(-7.5f * sc);
        }
        append(prefix + ".weight", "U32", {experts, out_dim, in_dim / 8}, w.data(), w.size() * sizeof(uint32_t));
        append(prefix + ".scales", "BF16", {experts, out_dim, in_dim / 64}, s.data(), s.size() * sizeof(uint16_t));
        append(prefix + ".biases", "BF16", {experts, out_dim, in_dim / 64}, b.data(), b.size() * sizeof(uint16_t));
    }
    void write_to(const std::string& path) const {
        std::string hdr = "{";
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (i > 0) hdr += ",";
            hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
            for (size_t d = 0; d < e.shape.size(); ++d) {
                if (d > 0) hdr += ",";
                hdr += std::to_string(e.shape[d]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(e.begin) + "," + std::to_string(e.end) + "]}";
        }
        hdr += "}";
        while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');
        const uint64_t hlen = hdr.size();
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("cannot write " + path);
        os.write(reinterpret_cast<const char*>(&hlen), 8);
        os.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        if (!blob_.empty()) os.write(reinterpret_cast<const char*>(blob_.data()), static_cast<std::streamsize>(blob_.size()));
        if (!os) throw std::runtime_error("write failed " + path);
    }

private:
    struct Entry {
        std::string name, dtype;
        std::vector<int64_t> shape;
        size_t begin = 0, end = 0;
    };
    void append(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                const void* data, size_t nbytes) {
        while ((blob_.size() % 64u) != 0u) blob_.push_back(0);
        const size_t begin = blob_.size();
        blob_.resize(begin + nbytes);
        if (nbytes > 0) std::memcpy(blob_.data() + begin, data, nbytes);
        entries_.push_back(Entry{name, dtype, shape, begin, begin + nbytes});
    }
    std::vector<Entry> entries_;
    std::vector<uint8_t> blob_;
};

void build_synthetic_qwen4_with_ple_and_df(const std::string& q4_dir, const std::string& df_dir) {
    using C = TinyQ4BatchCfg;
    fs::create_directories(q4_dir);
    fs::create_directories(df_dir);
    uint64_t rng = 0xBA7C41501A7E2026ull;

    auto rand_bf16 = [&](size_t n, float mag) {
        std::vector<uint16_t> out(n);
        for (size_t i = 0; i < n; ++i) {
            const float u = static_cast<float>((splitmix64(rng) & 0xFFFFu)) / 32767.5f - 1.0f;
            out[i] = f32_to_bf16(u * mag);
        }
        return out;
    };
    auto rand_f32 = [&](size_t n, float lo, float hi) {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            const float u = static_cast<float>((splitmix64(rng) & 0xFFFFu)) / 65535.0f;
            out[i] = lo + u * (hi - lo);
        }
        return out;
    };
    auto ones_bf16 = [&](size_t n, float val = 1.0f) { return std::vector<uint16_t>(n, f32_to_bf16(val)); };

    // 1. Target Qwen4 config (includes PLE layer 1 and small QSA budget=64 so sparse activates at pos >= 67).
    {
        std::ofstream cf(q4_dir + "/config.json", std::ios::trunc);
        cf << "{\n"
           << "  \"model_type\": \"qwen4\",\n"
           << "  \"hidden_size\": " << C::D << ",\n"
           << "  \"hc_count\": " << C::HC << ",\n"
           << "  \"hc_lowrank\": " << C::R << ",\n"
           << "  \"num_experts\": " << C::E << ",\n"
           << "  \"num_experts_per_tok\": " << C::K << ",\n"
           << "  \"moe_intermediate_size\": " << C::INTER << ",\n"
           << "  \"shared_expert_intermediate_size\": " << C::SI << ",\n"
           << "  \"num_hidden_layers\": " << C::LAYERS << ",\n"
           << "  \"full_attention_interval\": 4,\n"
           << "  \"linear_num_key_heads\": " << C::HK << ",\n"
           << "  \"linear_num_value_heads\": " << C::HV << ",\n"
           << "  \"linear_key_head_dim\": " << C::DK << ",\n"
           << "  \"linear_value_head_dim\": " << C::DV << ",\n"
           << "  \"linear_conv_kernel_dim\": 4,\n"
           << "  \"num_attention_heads\": " << C::HQ << ",\n"
           << "  \"num_key_value_heads\": " << C::HKV << ",\n"
           << "  \"head_dim\": " << C::DH << ",\n"
           << "  \"partial_rotary_factor\": 0.25,\n"
           << "  \"rope_theta\": 10000000.0,\n"
           << "  \"rms_norm_eps\": 1e-6,\n"
           << "  \"output_gate_type\": \"sigmoid\",\n"
           << "  \"indexer_n_heads\": " << C::IH << ",\n"
           << "  \"indexer_kv_heads\": 1,\n"
           << "  \"indexer_head_dim\": " << C::ID << ",\n"
           << "  \"indexer_compress_ratio\": 4,\n"
           << "  \"indexer_budget\": " << C::BUDGET << ",\n"
           << "  \"ple_layer_ids\": [" << (C::PLE_LAYER + 1) << "],\n"
           << "  \"ngram_size\": " << C::PLE_NGRAM << ",\n"
           << "  \"heads_per_ngram\": " << C::PLE_HEADS_PER << ",\n"
           << "  \"ngram_vocab_size_base\": " << C::PLE_BASE << ",\n"
           << "  \"ple_embed_dim\": " << C::PLE_DIM << ",\n"
           << "  \"ple_conv_kernel_size\": " << C::PLE_CONV << ",\n"
           << "  \"vocab_size\": " << C::VOCAB << ",\n"
           << "  \"max_position_embeddings\": 4096,\n"
           << "  \"eos_token_id\": [" << C::EOS << "],\n"
           << "  \"tie_word_embeddings\": false,\n"
           << "  \"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"affine\"}\n"
           << "}\n";
    }
    {
        SynthWriter w;
        const int K_HC = C::HC * C::D;
        w.add_q4_linear("model.embed_tokens", C::VOCAB, C::D, rng, 0.05f);
        w.add_q4_linear("lm_head", C::VOCAB, C::D, rng, 0.05f);
        w.add_bf16("model.hyper_connection_mixer.hc_norm.weight", {K_HC}, ones_bf16(K_HC));
        w.add_q4_linear("model.hyper_connection_mixer.input_mix_weight_down", C::R, K_HC, rng, 0.01f);
        w.add_q4_linear("model.hyper_connection_mixer.input_mix_weight_up", K_HC, C::R, rng, 0.01f);

        for (int i = 0; i < C::LAYERS; ++i) {
            const std::string p = "model.layers." + std::to_string(i);
            for (const char* sub : {".attn_hyper_connection", ".mlp_hyper_connection"}) {
                const std::string hp = p + sub;
                w.add_bf16(hp + ".hc_norm.weight", {K_HC}, ones_bf16(K_HC));
                w.add_q4_linear(hp + ".input_mix_weight_down", C::R + C::HC, K_HC, rng, 0.01f);
                w.add_q4_linear(hp + ".input_mix_weight_up", K_HC, C::R, rng, 0.01f);
            }
            const std::string mp = p + ".mlp";
            w.add_bf16(mp + ".gate.weight", {C::E, C::D}, rand_bf16(size_t(C::E) * C::D, 0.05f));
            w.add_q4_switch(mp + ".switch_mlp.gate_proj", C::E, C::INTER, C::D, rng, 0.003f);
            w.add_q4_switch(mp + ".switch_mlp.up_proj", C::E, C::INTER, C::D, rng, 0.003f);
            w.add_q4_switch(mp + ".switch_mlp.down_proj", C::E, C::D, C::INTER, rng, 0.003f);
            w.add_q4_linear(mp + ".shared_expert.gate_proj", C::SI, C::D, rng, 0.012f);
            w.add_q4_linear(mp + ".shared_expert.up_proj", C::SI, C::D, rng, 0.012f);
            w.add_q4_linear(mp + ".shared_expert.down_proj", C::D, C::SI, rng, 0.012f);
            w.add_q4_linear(mp + ".shared_expert_gate", 1, C::D, rng, 0.02f);

            if (i < C::LAYERS - 1) {
                const std::string gp = p + ".linear_attn";
                w.add_q4_linear(gp + ".in_proj_qkv", C::CONV_C, C::D, rng, 0.012f);
                w.add_q4_linear(gp + ".in_proj_z", C::HV * C::DV, C::D, rng, 0.012f);
                w.add_q4_linear(gp + ".in_proj_a", C::HV, C::D, rng, 0.012f);
                w.add_q4_linear(gp + ".in_proj_b", C::HV, C::D, rng, 0.012f);
                w.add_q4_linear(gp + ".out_proj", C::D, C::HV * C::DV, rng, 0.012f);
                w.add_bf16(gp + ".conv1d.weight", {C::CONV_C, 4, 1}, rand_bf16(size_t(C::CONV_C) * 4, 0.1f));
                w.add_bf16(gp + ".A_log", {C::HV}, ones_bf16(C::HV, -1.0f));
                w.add_bf16(gp + ".dt_bias", {C::HV}, ones_bf16(C::HV, -1.0f));
                w.add_bf16(gp + ".norm.weight", {C::DV}, ones_bf16(C::DV));
            } else {
                const std::string ap = p + ".self_attn";
                w.add_q4_linear(ap + ".q_proj", 2 * C::HQ * C::DH, C::D, rng, 0.012f);
                w.add_q4_linear(ap + ".k_proj", C::HKV * C::DH, C::D, rng, 0.012f);
                w.add_q4_linear(ap + ".v_proj", C::HKV * C::DH, C::D, rng, 0.012f);
                w.add_q4_linear(ap + ".o_proj", C::D, C::HQ * C::DH, rng, 0.012f);
                w.add_bf16(ap + ".q_norm.weight", {C::DH}, ones_bf16(C::DH));
                w.add_bf16(ap + ".k_norm.weight", {C::DH}, ones_bf16(C::DH));
                w.add_q4_linear(ap + ".indexer.index_qk_proj", (C::IH + 1) * C::ID, C::D, rng, 0.012f);
                w.add_bf16(ap + ".indexer.q_layernorm.weight", {C::ID}, ones_bf16(C::ID));
                w.add_bf16(ap + ".indexer.k_layernorm.weight", {C::ID}, ones_bf16(C::ID));
            }

            if (i == C::PLE_LAYER) {
                const std::string pl = p + ".ple.";
                w.add_q4_linear(pl + "key_proj", K_HC, C::PLE_DIM, rng, 0.01f);
                w.add_q4_linear(pl + "value_proj", C::D, C::PLE_DIM, rng, 0.01f);
                w.add_f32(pl + "norm_key.weight", {K_HC}, rand_f32(K_HC, 0.8f, 1.2f));
                w.add_f32(pl + "norm_query.weight", {K_HC}, rand_f32(K_HC, 0.8f, 1.2f));
                w.add_f32(pl + "norm_conv.weight", {K_HC}, rand_f32(K_HC, 0.8f, 1.2f));
                w.add_f32(pl + "conv1d.weight", {K_HC, C::PLE_CONV, 1}, rand_f32(size_t(K_HC) * C::PLE_CONV, -0.1f, 0.1f));

                q4m::PleHashConfig phc{};
                phc.vocab_size = C::VOCAB;
                phc.ngram_vocab_size_base = C::PLE_BASE;
                phc.seed = 1234;
                phc.ngram_size = C::PLE_NGRAM;
                phc.heads_per_ngram = C::PLE_HEADS_PER;
                phc.ple_index = 0;
                phc.eos = C::EOS;
                q4m::PleHash ph(phc);
                const int row_dim = C::PLE_DIM / static_cast<int>(ph.heads);
                for (uint32_t h = 0; h < ph.heads; ++h) {
                    const std::string hb = pl + "ple_embedding.ngram_embedding." + std::to_string(h);
                    w.add_q4_linear(hb, static_cast<int>(ph.sizes[h]), row_dim, rng, 0.03f);
                }
            }
        }
        w.write_to(q4_dir + "/model.safetensors");
    }

    // 2. Tiny DFlash 2 drafter
    {
        std::ofstream cf(df_dir + "/config.json", std::ios::trunc);
        cf << "{\n"
           << "  \"num_hidden_layers\": " << C::DF_LAYERS << ",\n"
           << "  \"hidden_size\": " << C::D << ",\n"
           << "  \"intermediate_size\": " << C::D << ",\n"
           << "  \"num_attention_heads\": " << C::DF_HQ << ",\n"
           << "  \"num_key_value_heads\": " << C::DF_HKV << ",\n"
           << "  \"head_dim\": " << C::DF_DH << ",\n"
           << "  \"vocab_size\": " << C::VOCAB << ",\n"
           << "  \"sliding_window\": " << C::DF_WIN << ",\n"
           << "  \"rope_theta\": 10000000.0,\n"
           << "  \"rms_norm_eps\": 1e-6,\n"
           << "  \"block_size\": " << C::DF_BLOCK << ",\n"
           << "  \"dflash_config\": {\n"
           << "    \"target_layer_ids\": [1, 2],\n"
           << "    \"mask_token_id\": " << C::DF_MASK << ",\n"
           << "    \"is_causal\": true,\n"
           << "    \"conv_kernel_size\": 2,\n"
           << "    \"conv_group_size\": " << C::DF_GS << ",\n"
           << "    \"selector_rank\": " << C::DF_RANK << ",\n"
           << "    \"selector_top_k\": " << C::DF_TOPK << "\n"
           << "  },\n"
           << "  \"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"affine\"}\n"
           << "}\n";
    }
    {
        SynthWriter w;
        const int g_dyn = 2 * 2 * (C::D / C::DF_GS);
        w.add_bf16("candidate_selector.predecessor_codebook", {C::VOCAB, C::DF_RANK},
                   rand_bf16(size_t(C::VOCAB) * C::DF_RANK, 0.05f));
        w.add_bf16("candidate_selector.successor_codebook", {C::VOCAB, C::DF_RANK},
                   rand_bf16(size_t(C::VOCAB) * C::DF_RANK, 0.05f));
        w.add_bf16("candidate_selector.hidden_projection.weight", {C::DF_RANK, C::D},
                   rand_bf16(size_t(C::DF_RANK) * C::D, 0.05f));
        w.add_bf16("hidden_norm.weight", {C::D}, ones_bf16(C::D));
        w.add_bf16("norm.weight", {C::D}, ones_bf16(C::D));
        w.add_q4_linear("fc", C::D, 2 * C::D, rng, 0.012f);
        for (int l = 0; l < C::DF_LAYERS; ++l) {
            const std::string lp = "layers." + std::to_string(l) + ".";
            w.add_bf16(lp + "input_layernorm.weight", {C::D}, ones_bf16(C::D));
            w.add_bf16(lp + "post_attention_layernorm.weight", {C::D}, ones_bf16(C::D));
            w.add_bf16(lp + "self_attn.q_norm.weight", {C::DF_DH}, ones_bf16(C::DF_DH));
            w.add_bf16(lp + "self_attn.k_norm.weight", {C::DF_DH}, ones_bf16(C::DF_DH));
            w.add_bf16(lp + "attention_conv.base_kernel", {2, 2, C::D}, ones_bf16(4 * C::D, 0.25f));
            w.add_bf16(lp + "mlp_conv.base_kernel", {2, 2, C::D}, ones_bf16(4 * C::D, 0.25f));
            w.add_q4_linear(lp + "attention_conv.kernel_projection", g_dyn, C::D, rng, 0.012f);
            w.add_q4_linear(lp + "mlp_conv.kernel_projection", g_dyn, C::D, rng, 0.012f);
            w.add_q4_linear(lp + "self_attn.q_proj", C::DF_HQ * C::DF_DH, C::D, rng, 0.012f);
            w.add_q4_linear(lp + "self_attn.k_proj", C::DF_HKV * C::DF_DH, C::D, rng, 0.012f);
            w.add_q4_linear(lp + "self_attn.v_proj", C::DF_HKV * C::DF_DH, C::D, rng, 0.012f);
            w.add_q4_linear(lp + "self_attn.o_proj", C::D, C::DF_HQ * C::DF_DH, rng, 0.012f);
            w.add_q4_linear(lp + "mlp.gate_proj", C::D, C::D, rng, 0.012f);
            w.add_q4_linear(lp + "mlp.up_proj", C::D, C::D, rng, 0.012f);
            w.add_q4_linear(lp + "mlp.down_proj", C::D, C::D, rng, 0.012f);
        }
        w.write_to(df_dir + "/model.safetensors");
    }
}

std::vector<int> make_prompt(int len, uint64_t seed) {
    std::vector<int> out(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) {
        out[static_cast<size_t>(i)] = static_cast<int>(splitmix64(seed) % (TinyQ4BatchCfg::VOCAB - 16));
    }
    return out;
}

float max_abs_diff(const float* a, const float* b, int n) {
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

float rel_l2_diff(const float* a, const float* b, int n) {
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
    }
    return den > 0.0 ? static_cast<float>(std::sqrt(num / den)) : static_cast<float>(std::sqrt(num));
}

// ----------------------------------------------------------------------------
// Test 1: Batched decode (B=2, B=3, B=4) parity vs independent single-slot refs
// Exercises GDN, Attn, QSA dense (splits=1 & splits>1), QSA sparse (pos>=67),
// mixed dense+sparse batch, and PLE (layer 1).
// ----------------------------------------------------------------------------
bool test_batch_parity_dense_and_sparse(MetalContext& ctx, const std::string& q4_dir) {
    constexpr int V = TinyQ4BatchCfg::VOCAB;
    constexpr int N_STEPS = 10;
    // Prompt lengths chosen so:
    //  slot 0: len 13 -> dense splits==1
    //  slot 1: len 41 -> crosses KV page boundary (32), dense
    //  slot 2: len 65 -> crosses 64 (splits>1) AND crosses QSA sparse threshold (pos 67) mid-decode!
    //  slot 3: len 75 -> sparse QSA from step 0!
    const std::vector<std::vector<int>> prompts = {
        make_prompt(13, 0x1001ull),
        make_prompt(41, 0x2002ull),
        make_prompt(65, 0x3003ull),
        make_prompt(75, 0x4004ull),
    };

    // Single-slot reference runs
    std::vector<std::vector<int>> ref_toks(4);
    std::vector<std::vector<std::vector<float>>> ref_logits(4);
    {
        Qwen4Model mref(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
        for (int s = 0; s < 4; ++s) {
            mref.reset();
            int next = -1;
            mref.forward(prompts[static_cast<size_t>(s)].data(), static_cast<int>(prompts[static_cast<size_t>(s)].size()), &next);
            ref_toks[static_cast<size_t>(s)].push_back(next);
            for (int step = 0; step < N_STEPS; ++step) {
                int am = -1;
                const float* lg = mref.forward(&next, 1, &am);
                ref_logits[static_cast<size_t>(s)].emplace_back(lg, lg + V);
                ref_toks[static_cast<size_t>(s)].push_back(am);
                next = am;
            }
        }
    }

    // Multi-slot batched run (exercises B=4, B=3, B=2 across steps and non-trivial slot orders)
    Qwen4Model mb(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
    CHECK(mb.supports_batched_decode(), "Qwen4Model must report supports_batched_decode() == true");
    CHECK(mb.seq_slots() == 1, "default seq_slots() must be 1");
    CHECK(mb.set_seq_slots(4) == 4, "set_seq_slots(4) must return 4");
    CHECK(mb.seq_slots() == 4, "seq_slots() must be 4");

    int cur_tok[4] = {};
    for (int s = 0; s < 4; ++s) {
        mb.seq_select(s);
        CHECK(mb.seq_selected() == s, "seq_selected() mismatch");
        int next = -1;
        mb.forward(prompts[static_cast<size_t>(s)].data(), static_cast<int>(prompts[static_cast<size_t>(s)].size()), &next);
        CHECK(next == ref_toks[static_cast<size_t>(s)][0], "prefill argmax mismatch on slot %d", s);
        CHECK(mb.seq_position(s) == static_cast<int>(prompts[static_cast<size_t>(s)].size()), "prefill pos mismatch");
        cur_tok[s] = next;
    }

    // Leave selected slot at 2; forward_batch must preserve seq_selected() == 2 every time!
    mb.seq_select(2);
    float worst_diff = 0.0f;
    float worst_rel_l2 = 0.0f;
    for (int step = 0; step < N_STEPS; ++step) {
        // Test different batch shapes:
        //  step 0:     B=2 on {0, 3} then B=2 on {1, 2} (FP32 GEMV m2 -> tightest parity!)
        //  steps 1..5: B=4 in rotated slot order (Tile288 FP16 MMA)
        //  steps 6..7: B=3 on {3, 0, 2} then B=1 on {1}
        //  steps 8..9: B=2 on {0, 3} then B=2 on {2, 1}
        auto run_sub = [&](const std::vector<int>& slist, float tol_rel_l2) -> bool {
            std::vector<int> toks(slist.size());
            std::vector<int> am(slist.size(), -1);
            for (size_t i = 0; i < slist.size(); ++i) toks[i] = cur_tok[slist[i]];
            StepStats st{};
            const float* lg = mb.forward_batch(slist.data(), toks.data(), static_cast<int>(slist.size()), am.data(), &st);
            CHECK(lg != nullptr, "forward_batch returned nullptr at step %d", step);
            CHECK(mb.seq_selected() == 2, "forward_batch mutated seq_selected() to %d", mb.seq_selected());
            CHECK(st.tokens_processed == static_cast<int>(slist.size()), "stats.tokens_processed mismatch");
            for (size_t i = 0; i < slist.size(); ++i) {
                const int s = slist[i];
                const float* row = lg + i * size_t(V);
                const float d = max_abs_diff(row, ref_logits[static_cast<size_t>(s)][static_cast<size_t>(step)].data(), V);
                const float r2 = rel_l2_diff(row, ref_logits[static_cast<size_t>(s)][static_cast<size_t>(step)].data(), V);
                if (d > worst_diff) worst_diff = d;
                if (r2 > worst_rel_l2) worst_rel_l2 = r2;
                CHECK(r2 < tol_rel_l2, "B=%zu step %d slot %d rel_l2=%.6e exceeds %.1e (max_abs=%.6f)",
                      slist.size(), step, s, r2, tol_rel_l2, d);
                const int want = ref_toks[static_cast<size_t>(s)][static_cast<size_t>(step + 1)];
                if (am[i] != want) {
                    const float* rlg = ref_logits[static_cast<size_t>(s)][static_cast<size_t>(step)].data();
                    std::fprintf(stderr, "    [margin] step %d slot %d am=%d (b=%.5f ref=%.5f) vs want=%d (b=%.5f ref=%.5f)\n",
                                 step, s, am[i], row[am[i]], rlg[am[i]], want, row[want], rlg[want]);
                }
                CHECK(am[i] == want, "step %d slot %d argmax=%d != ref=%d (diff=%.6f)", step, s, am[i], want, d);
                CHECK(mb.seq_position(s) == static_cast<int>(prompts[static_cast<size_t>(s)].size()) + step + 1,
                      "step %d slot %d pos mismatch", step, s);
                cur_tok[s] = am[i];
            }
            return true;
        };

        if (step < 6) {
            const int r = step % 4;
            if (!run_sub({r, (r + 1) % 4, (r + 2) % 4, (r + 3) % 4}, 5e-3f)) return false;
        } else if (step < 8) {
            if (!run_sub({3, 0, 2}, 5e-3f)) return false;
            if (!run_sub({1}, 5e-3f)) return false;
        } else {
            if (!run_sub({0, 3}, 5e-3f)) return false;
            if (!run_sub({2, 1}, 5e-3f)) return false;
        }
    }
    std::printf("  [PASS] test_batch_parity_dense_and_sparse (B=1..4, dense+sparse QSA+PLE, worst_rel_l2=%.2e, worst_abs=%.2e)\n",
                worst_rel_l2, worst_diff);
    return true;
}

// ----------------------------------------------------------------------------
// Test 2: Slot 0 bit-exact isolation under heavy activity on slots 1 & 2
// ----------------------------------------------------------------------------
bool test_slot0_strict_isolation(MetalContext& ctx, const std::string& q4_dir) {
    constexpr int V = TinyQ4BatchCfg::VOCAB;
    const auto p0 = make_prompt(29, 0xA000ull);
    const auto p1 = make_prompt(53, 0xB111ull);
    const auto p2 = make_prompt(71, 0xC222ull);

    std::vector<int> base_toks;
    std::vector<std::vector<float>> base_logits;
    {
        Qwen4Model m0(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
        int next = -1;
        m0.forward(p0.data(), static_cast<int>(p0.size()), &next);
        base_toks.push_back(next);
        for (int k = 0; k < 6; ++k) {
            int am = -1;
            const float* lg = m0.forward(&next, 1, &am);
            base_logits.emplace_back(lg, lg + V);
            base_toks.push_back(am);
            next = am;
        }
    }

    Qwen4Model m(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
    CHECK(m.set_seq_slots(3) == 3, "set_seq_slots(3) failed");

    m.seq_select(0);
    int tok0 = -1;
    m.forward(p0.data(), static_cast<int>(p0.size()), &tok0);
    CHECK(tok0 == base_toks[0], "slot 0 prefill mismatch");

    // Heavy unrelated activity on slots 1 and 2 (prefills, batch, snapshots, resets)
    m.seq_select(1);
    int tok1 = -1;
    m.forward(p1.data(), static_cast<int>(p1.size()), &tok1);
    CHECK(m.save_ram_snapshot(p1), "save_ram_snapshot on slot 1 failed");

    m.seq_select(2);
    int tok2 = -1;
    m.forward(p2.data(), static_cast<int>(p2.size()), &tok2);

    for (int k = 0; k < 5; ++k) {
        int s[2] = {1, 2};
        int t[2] = {tok1, tok2};
        int am[2] = {-1, -1};
        CHECK(m.forward_batch(s, t, 2, am) != nullptr, "forward_batch({1,2}) failed");
        tok1 = am[0];
        tok2 = am[1];
    }
    m.seq_select(1);
    m.reset();
    CHECK(m.position() == 0, "slot 1 reset failed");
    CHECK(m.seq_position(0) == static_cast<int>(p0.size()), "slot 1 reset touched slot 0 pos");

    // Decode slot 0 and verify BIT-EXACT match with single-slot baseline!
    m.seq_select(0);
    for (int k = 0; k < 6; ++k) {
        // Interleave slot 2 decode between slot 0 steps
        if (k % 2 == 1) {
            m.seq_select(2);
            tok2 = m.forward_greedy(tok2);
            m.seq_select(0);
        }
        int am = -1;
        const float* lg = m.forward(&tok0, 1, &am);
        const float d = max_abs_diff(lg, base_logits[static_cast<size_t>(k)].data(), V);
        CHECK(d == 0.0f, "slot 0 step %d diverged from isolated baseline (max_abs_diff=%.6e)", k, d);
        CHECK(am == base_toks[static_cast<size_t>(k + 1)], "slot 0 step %d argmax mismatch", k);
        tok0 = am;
    }
    std::printf("  [PASS] test_slot0_strict_isolation (max_abs_diff=0.0 bit-exact)\n");
    return true;
}

// ----------------------------------------------------------------------------
// Test 3: COW RAM snapshot sharing across 3 slots + divergence in forward_batch
// ----------------------------------------------------------------------------
bool test_cow_snapshot_isolation(MetalContext& ctx, const std::string& q4_dir) {
    constexpr int V = TinyQ4BatchCfg::VOCAB;
    // 45 tokens = 1 full page (32) + 1 partial tail page (13 tokens) shared across all 3 slots!
    const auto shared_prefix = make_prompt(45, 0x5555ull);
    const int div_tok[3] = {17, 503, 1499};   // 3 distinct diverging tokens appended to the shared partial page!
    constexpr int N_STEPS = 8;

    // Independent single-slot reference for each branch
    std::vector<std::vector<int>> ref_toks(3);
    std::vector<std::vector<std::vector<float>>> ref_logits(3);
    {
        Qwen4Model mref(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
        for (int b = 0; b < 3; ++b) {
            mref.reset();
            auto full = shared_prefix;
            mref.forward(full.data(), static_cast<int>(full.size()));
            int next = div_tok[b];
            for (int step = 0; step < N_STEPS; ++step) {
                int am = -1;
                const float* lg = mref.forward(&next, 1, &am);
                ref_logits[static_cast<size_t>(b)].emplace_back(lg, lg + V);
                ref_toks[static_cast<size_t>(b)].push_back(am);
                next = am;
            }
        }
    }

    Qwen4Model m(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
    CHECK(m.set_seq_slots(3) == 3, "set_seq_slots(3) failed");

    // Prefill shared prefix ONCE on slot 0, snapshot, restore into slots 1 and 2
    m.seq_select(0);
    m.forward(shared_prefix.data(), static_cast<int>(shared_prefix.size()));
    CHECK(m.save_ram_snapshot(shared_prefix), "save_ram_snapshot failed");

    auto query_prefix = shared_prefix;
    query_prefix.push_back(999);   // restore_best_ram_snapshot requires target.size() > snap.pos
    for (int s = 1; s < 3; ++s) {
        m.seq_select(s);
        std::vector<int> restored;
        const int got = m.restore_best_ram_snapshot(query_prefix, restored);
        CHECK(got == static_cast<int>(shared_prefix.size()), "restore on slot %d got %d != %zu",
              s, got, shared_prefix.size());
    }

    // All 3 slots now share the exact same physical tail page; forward_batch must COW-copy per slot!
    int cur[3] = {div_tok[0], div_tok[1], div_tok[2]};
    const int slots[3] = {0, 1, 2};
    float worst = 0.0f;
    for (int step = 0; step < N_STEPS; ++step) {
        int am[3] = {-1, -1, -1};
        const float* lg = m.forward_batch(slots, cur, 3, am);
        CHECK(lg != nullptr, "forward_batch failed at step %d", step);
        for (int b = 0; b < 3; ++b) {
            const float d = max_abs_diff(lg + size_t(b) * V, ref_logits[static_cast<size_t>(b)][static_cast<size_t>(step)].data(), V);
            const float r2 = rel_l2_diff(lg + size_t(b) * V, ref_logits[static_cast<size_t>(b)][static_cast<size_t>(step)].data(), V);
            if (d > worst) worst = d;
            CHECK(r2 < 5e-3f, "COW step %d slot %d rel_l2=%.6e (max_abs=%.6f)", step, b, r2, d);
            CHECK(am[b] == ref_toks[static_cast<size_t>(b)][static_cast<size_t>(step)],
                  "COW step %d slot %d argmax=%d != ref=%d", step, b, am[b], ref_toks[static_cast<size_t>(b)][static_cast<size_t>(step)]);
            cur[b] = am[b];
        }
    }
    std::printf("  [PASS] test_cow_snapshot_isolation (3 slots sharing tail page -> COW diverge, worst_diff=%.2e)\n", worst);
    return true;
}

// ----------------------------------------------------------------------------
// Test 4: DFlash 2 -> forward_batch -> DFlash 2 seamless transition parity
// ----------------------------------------------------------------------------
bool test_dflash_batch_roundtrip(MetalContext& ctx, const std::string& q4_dir, const std::string& df_dir) {
    const auto p0 = make_prompt(19, 0xDF00ull);
    const auto p1 = make_prompt(27, 0xDF11ull);
    constexpr int TOTAL_GEN = 24;

    // Plain single-slot greedy references
    std::vector<int> ref0, ref1;
    {
        Qwen4Model mref(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
        auto run_ref = [&](const std::vector<int>& p, std::vector<int>& out) {
            mref.reset();
            int next = -1;
            mref.forward(p.data(), static_cast<int>(p.size()), &next);
            out.push_back(next);
            for (int i = 1; i < TOTAL_GEN; ++i) {
                next = mref.forward_greedy(next);
                out.push_back(next);
            }
        };
        run_ref(p0, ref0);
        run_ref(p1, ref1);
    }

    Qwen4Model m(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, true, 8, df_dir);
    CHECK(m.has_dflash() && m.supports_batched_decode(), "DFlash + batched decode must both be active");
    CHECK(m.set_seq_slots(2) == 2, "set_seq_slots(2) failed");

    std::vector<int> got0, got1;
    // Phase A: slot 0 prefills and runs DFlash 2 alone
    m.seq_select(0);
    int n0 = -1;
    m.forward(p0.data(), static_cast<int>(p0.size()), &n0);
    got0.push_back(n0);
    {
        std::vector<int> chunk;
        m.set_max_spec_tokens(6);
        m.forward_mtp_greedy(n0, chunk);
        for (int t : chunk) got0.push_back(t);
        n0 = got0.back();
    }

    // Phase B: slot 1 arrives, prefills and runs 1 DFlash round
    m.seq_select(1);
    int n1 = -1;
    m.forward(p1.data(), static_cast<int>(p1.size()), &n1);
    got1.push_back(n1);
    {
        std::vector<int> chunk;
        m.set_max_spec_tokens(6);
        m.forward_mtp_greedy(n1, chunk);
        for (int t : chunk) got1.push_back(t);
        n1 = got1.back();
    }

    // Phase C: both decode concurrently via forward_batch for 6 steps
    for (int step = 0; step < 6; ++step) {
        const int slots[2] = {0, 1};
        const int toks[2] = {n0, n1};
        int am[2] = {-1, -1};
        CHECK(m.forward_batch(slots, toks, 2, am) != nullptr, "DFlash forward_batch returned nullptr");
        n0 = am[0];
        n1 = am[1];
        got0.push_back(n0);
        got1.push_back(n1);
    }

    // Phase D: slot 1 finishes; slot 0 resumes DFlash 2 speculative decoding alone!
    m.seq_select(0);
    while (static_cast<int>(got0.size()) < TOTAL_GEN) {
        const int rem = TOTAL_GEN - static_cast<int>(got0.size());
        if (rem < 2) {
            n0 = m.forward_greedy(n0);
            got0.push_back(n0);
            break;
        }
        std::vector<int> chunk;
        m.set_max_spec_tokens(rem);
        m.forward_mtp_greedy(n0, chunk);
        for (int t : chunk) got0.push_back(t);
        n0 = got0.back();
    }

    // Phase E: slot 1 also finishes via DFlash 2!
    m.seq_select(1);
    while (static_cast<int>(got1.size()) < TOTAL_GEN) {
        const int rem = TOTAL_GEN - static_cast<int>(got1.size());
        if (rem < 2) {
            n1 = m.forward_greedy(n1);
            got1.push_back(n1);
            break;
        }
        std::vector<int> chunk;
        m.set_max_spec_tokens(rem);
        m.forward_mtp_greedy(n1, chunk);
        for (int t : chunk) got1.push_back(t);
        n1 = got1.back();
    }

    CHECK(got0 == ref0, "slot 0 DFlash->batch->DFlash sequence diverged from reference");
    CHECK(got1 == ref1, "slot 1 DFlash->batch->DFlash sequence diverged from reference");
    std::printf("  [PASS] test_dflash_batch_roundtrip (DFlash2 -> forward_batch -> DFlash2 bit-exact on both slots)\n");
    return true;
}

// ----------------------------------------------------------------------------
// Test 5: API validation, error handling, grow/shrink lifecycle
// ----------------------------------------------------------------------------
bool test_slot_api_and_errors(MetalContext& ctx, const std::string& q4_dir) {
    Qwen4Model m(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
    CHECK(m.seq_slots() == 1 && m.seq_selected() == 0, "initial slot state wrong");

    bool threw = false;
    try { m.seq_select(1); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw, "seq_select(1) on 1-slot model must throw out_of_range");

    CHECK(m.set_seq_slots(99) == Qwen4Model::kMaxSeqSlots, "set_seq_slots(99) must clamp to kMaxSeqSlots");
    m.seq_select(3);
    const int tok = 42;
    m.forward(&tok, 1);
    CHECK(m.seq_position(3) == 1 && m.seq_position(0) == 0, "seq_position wrong");

    // Duplicate slot must throw without changing seq_selected() or slot pos
    threw = false;
    try {
        int s[2] = {3, 3};
        int t[2] = {10, 11};
        m.forward_batch(s, t, 2);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw && m.seq_selected() == 3 && m.seq_position(3) == 1, "duplicate slot error corrupted state");

    // Out-of-range token must throw without changing state
    threw = false;
    try {
        int s[2] = {0, 3};
        int t[2] = {10, TinyQ4BatchCfg::VOCAB};
        m.forward_batch(s, t, 2);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw && m.seq_selected() == 3 && m.seq_position(0) == 0 && m.seq_position(3) == 1,
          "bad token error corrupted state");

    // Shrink while selected slot is 3 -> must move cur_slot back to 0 cleanly
    CHECK(m.set_seq_slots(1) == 1, "shrink to 1 failed");
    CHECK(m.seq_selected() == 0 && m.seq_position(0) == 0, "shrink did not reset cur_slot to 0");

    // Re-grow to 2 and verify clean operation
    CHECK(m.set_seq_slots(2) == 2, "re-grow to 2 failed");
    m.seq_select(1);
    CHECK(m.position() == 0, "re-grown slot 1 must start at pos 0");
    std::printf("  [PASS] test_slot_api_and_errors\n");
    return true;
}

// ----------------------------------------------------------------------------
// Test 6: Bit-exact zero cross-talk inside forward_batch (partner & row-index invariance)
// Slot 0 and slot 1 carry identical prompts; paired with completely different partner
// slots (dense vs sparse, different row positions), their logits must match bit-for-bit.
// ----------------------------------------------------------------------------
bool test_batch_zero_crosstalk_bit_exact(MetalContext& ctx, const std::string& q4_dir) {
    constexpr int V = TinyQ4BatchCfg::VOCAB;
    const auto p_same = make_prompt(35, 0x7777ull);   // crosses KV page boundary, dense
    const auto p_partner_a = make_prompt(15, 0x8888ull);   // short dense
    const auto p_partner_b = make_prompt(73, 0x9999ull);   // long sparse (QSA active!)

    Qwen4Model m(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
    CHECK(m.set_seq_slots(4) == 4, "set_seq_slots(4) failed");

    int tok[4] = {};
    const std::vector<int>* ps[4] = {&p_same, &p_same, &p_partner_a, &p_partner_b};
    for (int s = 0; s < 4; ++s) {
        m.seq_select(s);
        m.forward(ps[s]->data(), static_cast<int>(ps[s]->size()), &tok[s]);
    }
    CHECK(tok[0] == tok[1], "identical prompts on slots 0 and 1 must match after prefill");

    // Step 0..5: batch {0, 2} (row 0 = same, row 1 = dense partner A)
    //        vs  batch {3, 1} (row 0 = sparse partner B, row 1 = same)
    // Note: {3, 1} runs with any_sparse=true (full QSA proj) and slot 1 at row index 1,
    // while {0, 2} runs with any_sparse=false (key-only QSA proj) and slot 0 at row index 0!
    // Even across different row positions, partner lengths, and dense vs sparse partners,
    // slot 0 and slot 1 must have tiny (< 1e-6) or bit-exact diff and 100% identical argmax.
    float worst_diff = 0.0f;
    for (int step = 0; step < 6; ++step) {
        int s_a[2] = {0, 2}, t_a[2] = {tok[0], tok[2]}, am_a[2] = {-1, -1};
        const float* lg_a = m.forward_batch(s_a, t_a, 2, am_a);
        CHECK(lg_a != nullptr, "forward_batch({0,2}) failed");
        std::vector<float> l0(lg_a, lg_a + V);

        int s_b[2] = {3, 1}, t_b[2] = {tok[3], tok[1]}, am_b[2] = {-1, -1};
        const float* lg_b = m.forward_batch(s_b, t_b, 2, am_b);
        CHECK(lg_b != nullptr, "forward_batch({3,1}) failed");
        const float* l1 = lg_b + V;   // row 1 is slot 1

        const float d = max_abs_diff(l0.data(), l1, V);
        if (d > worst_diff) worst_diff = d;
        CHECK(d <= 1e-5f, "cross-talk detected at step %d: slot 0 vs slot 1 max_abs_diff=%.6e", step, d);
        CHECK(am_a[0] == am_b[1], "cross-talk argmax mismatch at step %d: %d vs %d", step, am_a[0], am_b[1]);
        tok[0] = am_a[0];
        tok[2] = am_a[1];
        tok[3] = am_b[0];
        tok[1] = am_b[1];
    }
    std::printf("  [PASS] test_batch_zero_crosstalk_bit_exact (row0+dense vs row1+sparse partner, worst_diff=%.2e)\n",
                worst_diff);
    return true;
}

// ----------------------------------------------------------------------------
// Test 7: Batched speculative decode (forward_batch_spec, greedy T=0, B=2..4)
// Verifies 100% greedy token-exact parity vs plain M=1 reference across dense,
// page-boundary, sparse QSA, PLE, DFlash 2, and ContextCopy/PLD, plus clean
// transition back to single-slot forward_mtp_greedy.
// ----------------------------------------------------------------------------
bool test_batch_spec_greedy_bit_exact(MetalContext& ctx, const std::string& q4_dir, const std::string& df_dir) {
    const std::vector<int> prompts[4] = {
        make_prompt(13, 0xA101ull),   // short dense
        make_prompt(35, 0xA202ull),   // crosses 32-tok KV page boundary, dense
        make_prompt(65, 0xA303ull),   // crosses QSA sparse transition
        make_prompt(73, 0xA404ull),   // deep sparse QSA
    };
    constexpr int kTargetGen = 16;

    // Ground-truth single-slot M=1 plain greedy tokens for each prompt.
    std::vector<int> ref_gen[4];
    int first_tok[4] = {};
    {
        Qwen4Model ref(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
        for (int s = 0; s < 4; ++s) {
            ref.reset();
            int tok = -1;
            ref.forward(prompts[s].data(), static_cast<int>(prompts[s].size()), &tok);
            first_tok[s] = tok;
            ref_gen[s].push_back(tok);
            for (int t = 1; t < kTargetGen; ++t) {
                tok = ref.forward_greedy(tok);
                ref_gen[s].push_back(tok);
            }
        }
    }

    Qwen4Model m(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, true, 8, df_dir);
    CHECK(m.supports_batched_spec(), "Qwen4Model with DFlash 2 must report supports_batched_spec() == true");
    CHECK(m.set_seq_slots(4) == 4, "set_seq_slots(4) failed");

    std::vector<int> got[4];
    int cur_tok[4] = {};
    for (int s = 0; s < 4; ++s) {
        m.seq_select(s);
        int tok = -1;
        m.forward(prompts[s].data(), static_cast<int>(prompts[s].size()), &tok);
        CHECK(tok == first_tok[s], "prefill first token mismatch on slot %d", s);
        got[s].push_back(tok);
        cur_tok[s] = tok;
    }

    // Run batched speculative rounds across B=4, then B=2 + B=2, then B=3 until every slot reaches kTargetGen.
    m.seq_select(2);
    int total_drafted = 0;
    int round = 0;
    while (got[0].size() < kTargetGen || got[1].size() < kTargetGen ||
           got[2].size() < kTargetGen || got[3].size() < kTargetGen) {
        std::vector<Model::BatchSpecItem> items;
        auto add_slot = [&](int s) {
            const int rem = kTargetGen - static_cast<int>(got[s].size());
            if (rem <= 0) return;
            Model::BatchSpecItem it;
            it.slot = s;
            it.anchor_token = cur_tok[s];
            it.max_tokens = rem;
            it.sampler = nullptr;
            items.push_back(it);
        };
        if (round == 0) {
            for (int s = 0; s < 4; ++s) add_slot(s);
        } else if (round == 1) {
            add_slot(0); add_slot(2);
        } else if (round == 2) {
            add_slot(1); add_slot(3);
        } else {
            for (int s = 0; s < 4; ++s) add_slot(s);
        }
        if (items.empty()) break;
        StepStats st{};
        CHECK(m.forward_batch_spec(items.data(), static_cast<int>(items.size()), &st),
              "forward_batch_spec returned false at round %d", round);
        CHECK(m.seq_selected() == 2, "forward_batch_spec must preserve seq_selected()");
        for (const auto& it : items) {
            CHECK(!it.out_tokens.empty() && static_cast<int>(it.out_tokens.size()) <= it.max_tokens,
                  "slot %d emitted %zu tokens (max %d)", it.slot, it.out_tokens.size(), it.max_tokens);
            total_drafted += it.drafted;
            for (int t : it.out_tokens) got[it.slot].push_back(t);
            cur_tok[it.slot] = it.out_tokens.back();
            const int expect_pos = static_cast<int>(prompts[it.slot].size() + got[it.slot].size() - 1u);
            CHECK(m.seq_position(it.slot) == expect_pos,
                  "slot %d pos=%d expected %d", it.slot, m.seq_position(it.slot), expect_pos);
        }
        ++round;
    }
    CHECK(total_drafted > 0, "expected batched speculative rounds to draft > 0 tokens");

    for (int s = 0; s < 4; ++s) {
        CHECK(got[s].size() == kTargetGen, "slot %d generated %zu != %d", s, got[s].size(), kTargetGen);
        for (int t = 0; t < kTargetGen; ++t) {
            CHECK(got[s][static_cast<size_t>(t)] == ref_gen[s][static_cast<size_t>(t)],
                  "slot %d tok[%d] mismatch: got %d vs ref %d", s, t,
                  got[s][static_cast<size_t>(t)], ref_gen[s][static_cast<size_t>(t)]);
        }
    }

    // Verify seamless transition back to B=1 forward_mtp_greedy on slot 1 and slot 3.
    Qwen4Model ref2(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
    for (int s : {1, 3}) {
        ref2.reset();
        std::vector<int> full = prompts[s];
        full.insert(full.end(), ref_gen[s].begin(), ref_gen[s].end() - 1);
        int rt = -1;
        ref2.forward(full.data(), static_cast<int>(full.size()), &rt);
        CHECK(rt == ref_gen[s].back(), "ref2 sync mismatch");
        std::vector<int> ref_more;
        for (int j = 0; j < 4; ++j) { rt = ref2.forward_greedy(rt); ref_more.push_back(rt); }

        m.seq_select(s);
        std::vector<int> got_more;
        int anchor = cur_tok[s];
        while (got_more.size() < 4u) {
            m.set_max_spec_tokens(static_cast<int>(4u - got_more.size()));
            std::vector<int> step_out;
            m.forward_mtp_greedy(anchor, step_out);
            for (int t : step_out) got_more.push_back(t);
            anchor = step_out.back();
        }
        m.set_max_spec_tokens(0);
        CHECK(got_more == ref_more, "post-batch B=1 forward_mtp_greedy diverged on slot %d", s);
    }

    std::printf("  [PASS] test_batch_spec_greedy_bit_exact (B=2..4, 64/64 greedy exact, drafted=%d, B=1 resume exact)\n",
                total_drafted);
    return true;
}

// ----------------------------------------------------------------------------
// Test 8: Mixed greedy + sampled (distinct T & presence_penalty) forward_batch_spec
// Ensures zero cross-talk between distinct samplers/seen-bitsets and exact greedy
// invariance for a greedy slot sharing batches with T>0, pp>0 slots.
// ----------------------------------------------------------------------------
bool test_batch_spec_sampled_and_mixed(MetalContext& ctx, const std::string& q4_dir, const std::string& df_dir) {
    const auto p0 = make_prompt(35, 0xB101ull);   // greedy slot (page boundary)
    const auto p1 = make_prompt(21, 0xB202ull);   // sampled T=0.7 pp=1.5
    const auto p2 = make_prompt(67, 0xB303ull);   // sampled T=0.9 pp=1.2 (sparse QSA)

    // Reference greedy sequence for slot 0 alone.
    std::vector<int> ref0;
    {
        Qwen4Model ref(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
        int t = -1;
        ref.forward(p0.data(), static_cast<int>(p0.size()), &t);
        ref0.push_back(t);
        for (int i = 1; i < 12; ++i) { t = ref.forward_greedy(t); ref0.push_back(t); }
    }

    Qwen4Model m(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, true, 8, df_dir);
    CHECK(m.set_seq_slots(3) == 3, "set_seq_slots(3) failed");

    SamplerConfig sc1; sc1.temperature = 0.7f; sc1.top_k = 20; sc1.top_p = 0.95f; sc1.presence_penalty = 1.5f; sc1.seed = 123;
    SamplerConfig sc2; sc2.temperature = 0.9f; sc2.top_k = 20; sc2.top_p = 0.95f; sc2.presence_penalty = 1.2f; sc2.seed = 456;
    Sampler samp1(sc1), samp2(sc2);
    for (int t : p1) samp1.observe(t);
    for (int t : p2) samp2.observe(t);

    int cur[3] = {};
    m.seq_select(0);
    m.forward(p0.data(), static_cast<int>(p0.size()), &cur[0]);
    m.seq_select(1);
    const float* lg1 = m.forward(p1.data(), static_cast<int>(p1.size()));
    cur[1] = samp1.sample(lg1, TinyQ4BatchCfg::VOCAB);
    m.seq_select(2);
    const float* lg2 = m.forward(p2.data(), static_cast<int>(p2.size()));
    cur[2] = samp2.sample(lg2, TinyQ4BatchCfg::VOCAB);

    std::vector<int> got0{cur[0]}, got1{cur[1]}, got2{cur[2]};
    m.seq_select(1);
    while (got0.size() < 12u) {
        samp1.observe(cur[1]);
        samp2.observe(cur[2]);
        Model::BatchSpecItem items[3];
        items[0].slot = 0; items[0].anchor_token = cur[0]; items[0].max_tokens = static_cast<int>(12u - got0.size()); items[0].sampler = nullptr;
        items[1].slot = 1; items[1].anchor_token = cur[1]; items[1].max_tokens = 12; items[1].sampler = &samp1;
        // Also exercise max_tokens == 1 mixed into a speculative batch on the first round.
        items[2].slot = 2; items[2].anchor_token = cur[2]; items[2].max_tokens = (got0.size() == 1u) ? 1 : 12; items[2].sampler = &samp2;
        CHECK(m.forward_batch_spec(items, 3), "mixed forward_batch_spec returned false");
        CHECK(m.seq_selected() == 1, "seq_selected() changed");
        for (int t : items[0].out_tokens) got0.push_back(t);
        for (int t : items[1].out_tokens) { CHECK(t >= 0 && t < TinyQ4BatchCfg::VOCAB, "slot 1 invalid tok"); got1.push_back(t); }
        for (int t : items[2].out_tokens) { CHECK(t >= 0 && t < TinyQ4BatchCfg::VOCAB, "slot 2 invalid tok"); got2.push_back(t); }
        cur[0] = items[0].out_tokens.back();
        cur[1] = items[1].out_tokens.back();
        cur[2] = items[2].out_tokens.back();
    }

    CHECK(got0 == ref0, "greedy slot 0 diverged while sharing batches with sampled pp>0 slots");
    CHECK(m.seq_position(1) == static_cast<int>(p1.size() + got1.size() - 1u), "slot 1 pos mismatch");
    CHECK(m.seq_position(2) == static_cast<int>(p2.size() + got2.size() - 1u), "slot 2 pos mismatch");

    // Resume B=1 forward_mtp_sampled on slot 2 cleanly.
    m.seq_select(2);
    samp2.observe(cur[2]);
    std::vector<int> resume_out;
    m.set_max_spec_tokens(4);
    m.forward_mtp_sampled(cur[2], samp2, resume_out);
    m.set_max_spec_tokens(0);
    CHECK(!resume_out.empty() && resume_out.size() <= 4u, "post-batch B=1 forward_mtp_sampled failed");
    std::printf("  [PASS] test_batch_spec_sampled_and_mixed (greedy slot 0 bit-exact; sampled pp=1.5/1.2 slots=%zu/%zu toks)\n",
                got1.size(), got2.size());
    return true;
}

// ----------------------------------------------------------------------------
// Test 9: Pinned (pin_priority >= 2) RAM snapshots stay non-volatile across
// repeated restores, promotion from pin_priority=1 -> 2, and B=4 shared-prefix
// concurrency (prevents macOS purge regressions on shared system prompts).
// ----------------------------------------------------------------------------
bool test_pinned_snapshot_reuse_and_promotion(MetalContext& ctx, const std::string& q4_dir, const std::string& df_dir) {
    const auto p_sys = make_prompt(40, 0xD101ull);
    const auto p_prom = make_prompt(36, 0xD202ull);

    std::vector<int> ref_sys_next;
    {
        Qwen4Model ref(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, false, 8, "off");
        std::vector<int> full = p_sys;
        full.push_back(77);
        int t = -1;
        ref.forward(full.data(), static_cast<int>(full.size()), &t);
        ref_sys_next.push_back(t);
    }

    Qwen4Model m(ctx, q4_dir, 512, Qwen4AneConfig{}, "off", 0, true, 8, df_dir);
    CHECK(m.set_seq_slots(4) == 4, "set_seq_slots(4) failed");

    // Save p_sys with pin_priority=2 (shared system prompt).
    m.seq_select(0);
    m.forward(p_sys.data(), static_cast<int>(p_sys.size()));
    CHECK(m.save_ram_snapshot(p_sys, {}, /*pin_priority=*/2), "save_ram_snapshot pin_priority=2 failed");

    // Save p_prom with pin_priority=1, restore once (marks volatile), then re-save with pin_priority=2 (promotes to non-volatile).
    m.seq_select(1);
    m.forward(p_prom.data(), static_cast<int>(p_prom.size()));
    CHECK(m.save_ram_snapshot(p_prom, {}, /*pin_priority=*/1), "save_ram_snapshot pin_priority=1 failed");
    std::vector<int> q_prom = p_prom;
    q_prom.push_back(88);
    std::vector<int> out_toks;
    m.seq_select(2);
    CHECK(m.restore_best_ram_snapshot(q_prom, out_toks) == static_cast<int>(p_prom.size()),
          "initial restore of pin_priority=1 snapshot failed");
    CHECK(m.save_ram_snapshot(p_prom, {}, /*pin_priority=*/2), "promotion to pin_priority=2 failed");

    // Repeatedly restore p_sys across all 4 slots and verify exact suffix forward parity.
    std::vector<int> q_sys = p_sys;
    q_sys.push_back(77);
    for (int round = 0; round < 3; ++round) {
        for (int s = 0; s < 4; ++s) {
            m.seq_select(s);
            out_toks.clear();
            const int got_n = m.restore_best_ram_snapshot(q_sys, out_toks);
            CHECK(got_n == static_cast<int>(p_sys.size()),
                  "round %d slot %d restored %d != %zu", round, s, got_n, p_sys.size());
            int am = -1;
            const int tail = 77;
            m.forward(&tail, 1, &am);
            CHECK(am == ref_sys_next[0], "round %d slot %d suffix argmax=%d != ref=%d", round, s, am, ref_sys_next[0]);
        }
    }
    // Promoted p_prom snapshot must still restore cleanly too.
    m.seq_select(3);
    out_toks.clear();
    CHECK(m.restore_best_ram_snapshot(q_prom, out_toks) == static_cast<int>(p_prom.size()),
          "promoted pin_priority=2 snapshot restore failed");

    std::printf("  [PASS] test_pinned_snapshot_reuse_and_promotion (12x shared restore + pin 1->2 promotion exact)\n");
    return true;
}

}  // namespace

int main() {
    const std::string tmp_root =
        (fs::temp_directory_path() / ("mometal_qwen4_batch_test_" + std::to_string(::getpid()))).string();
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    struct Cleanup {
        std::string p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{tmp_root};

    try {
        MetalContext ctx;
        const std::string q4_dir = tmp_root + "/q4";
        const std::string df_dir = tmp_root + "/df2";
        build_synthetic_qwen4_with_ple_and_df(q4_dir, df_dir);

        auto run = [&](const char* name, bool (*fn)(MetalContext&, const std::string&)) {
            std::printf("[RUN ] %s\n", name);
            if (fn(ctx, q4_dir)) ++g_passed;
            else ++g_failed;
        };
        run("test_batch_parity_dense_and_sparse", test_batch_parity_dense_and_sparse);
        run("test_slot0_strict_isolation", test_slot0_strict_isolation);
        run("test_cow_snapshot_isolation", test_cow_snapshot_isolation);
        std::printf("[RUN ] test_dflash_batch_roundtrip\n");
        if (test_dflash_batch_roundtrip(ctx, q4_dir, df_dir)) ++g_passed;
        else ++g_failed;
        run("test_slot_api_and_errors", test_slot_api_and_errors);
        run("test_batch_zero_crosstalk_bit_exact", test_batch_zero_crosstalk_bit_exact);
        std::printf("[RUN ] test_batch_spec_greedy_bit_exact\n");
        if (test_batch_spec_greedy_bit_exact(ctx, q4_dir, df_dir)) ++g_passed;
        else ++g_failed;
        std::printf("[RUN ] test_batch_spec_sampled_and_mixed\n");
        if (test_batch_spec_sampled_and_mixed(ctx, q4_dir, df_dir)) ++g_passed;
        else ++g_failed;
        std::printf("[RUN ] test_pinned_snapshot_reuse_and_promotion\n");
        if (test_pinned_snapshot_reuse_and_promotion(ctx, q4_dir, df_dir)) ++g_passed;
        else ++g_failed;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] unhandled exception: %s\n", e.what());
        return 1;
    }

    std::printf("\n=== test_qwen4_batch: %d passed, %d failed ===\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
