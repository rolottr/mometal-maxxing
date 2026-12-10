#pragma once

#include "../spec/spec_engine.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mi {

class Sampler;
class Tokenizer;

struct EncodedImage {
    uint64_t content_hash = 0;
    int grid_t = 1;
    int grid_h = 0; // patch grid height (multiple of spatial_merge_size=2)
    int grid_w = 0; // patch grid width  (multiple of spatial_merge_size=2)
    int num_tokens() const { return grid_t * (grid_h / 2) * (grid_w / 2); }
    // Immutable float32 embeddings [num_tokens, out_hidden_size]. Copies of an EncodedImage share them.
    std::shared_ptr<const std::vector<float>> embeddings_shared;
    const float* embeddings_data() const { return embeddings_shared ? embeddings_shared->data() : nullptr; }
    size_t embeddings_size() const { return embeddings_shared ? embeddings_shared->size() : 0u; }
    bool embeddings_empty() const { return !embeddings_shared || embeddings_shared->empty(); }
};

struct ModelInfo {
    std::string arch;         // "qwen38" or "inkling2"
    std::string model_dir;
    std::string quant_desc;
    int vocab_size = 0;
    int hidden_size = 0;
    int num_layers = 0;
    int num_visits = 0;
    int max_seq_len = 0;
    std::vector<int> eos_token_ids;
    size_t mapped_weight_bytes = 0;
    size_t kv_cache_bytes = 0;
    double load_time_ms = 0.0;
};

struct StepStats {
    double gpu_ms = 0.0;
    int tokens_processed = 0;
    int mtp_accepted = 0;
    int mtp_drafted = 0;
    int pld_hits = 0;
};

class Model {
public:
    virtual ~Model() = default;

    virtual const ModelInfo& info() const = 0;

    // Resets the KV, recurrent and conv caches to position 0.
    virtual void reset() = 0;

    // Rewinds model state to `target_pos` (default supports rewinding to 0 via reset()).
    virtual bool rewind_to(int target_pos) {
        if (target_pos == 0) {
            reset();
            return true;
        }
        return false;
    }

    // Current sequence position (number of tokens in the cache).
    virtual int position() const = 0;

    // Architectural speculative capabilities (gates Wide-DAG strictly on supports_tree_gdn).
    virtual spec::SpecCapabilities spec_capabilities() const { return {}; }

    // Runs the forward pass on tokens[0..n-1] and advances the cache by n.
    // Returns a pointer to a shared GPU buffer holding the logits [vocab_size] of the last token.
    // If out_argmax != nullptr, also computes the argmax on the GPU and writes the top token ID.
    virtual const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) = 0;

    // Greedy decode step: feeds one token and returns the next token ID. The argmax runs on the GPU,
    // so the logits are not read on the CPU.
    virtual int forward_greedy(int token, StepStats* stats = nullptr) = 0;

    // MTP / DFlash speculative decoding (optional, active when --mtp or --dflash is loaded)
    virtual bool has_mtp() const { return false; }
    virtual bool has_dflash() const { return false; }
    virtual int mtp_depth() const { return 0; }

    // Runs one speculative draft-and-verify round starting from `anchor_token`, the most recently emitted
    // token, which has not yet been fed into the target cache.
    // Appends 1..(depth+1) tokens to `out_tokens`, each the target's greedy choice; the last is the bonus or
    // correction token. Advances the target and drafter caches and rolls back rejected draft tokens.
    virtual void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) {
        int next = forward_greedy(anchor_token, stats);
        out_tokens.push_back(next);
    }

    // Speculative draft-and-verify round with rejection sampling, for temperature > 0 or penalties.
    virtual bool supports_mtp_sampled() const { return false; }
    virtual void forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats = nullptr) {
        (void)sampler;
        int next = forward_greedy(anchor_token, stats);
        out_tokens.push_back(next);
    }

    // Optional upper bound on tokens accepted in the next speculative round (<= 0 means unlimited).
    // It keeps a wide speculative round from advancing position() past max_tokens.
    virtual void set_max_spec_tokens(int max_tokens) { (void)max_tokens; }

    // Vision / multimodal input (optional, active when the model has a vision_tower)
    virtual bool has_vision() const { return false; }
    virtual int image_token_id() const { return -1; }
    virtual EncodedImage encode_image_url(const std::string& url) {
        (void)url;
        throw std::runtime_error("This model does not support vision inputs");
    }
    virtual int count_image_tokens_url(const std::string& url) const {
        (void)url;
        throw std::runtime_error("This model does not support vision inputs");
    }
    virtual const float* forward_multimodal(
        const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
        int* out_argmax = nullptr, StepStats* stats = nullptr
    ) {
        (void)images;
        return forward(tokens, n_tokens, out_argmax, stats);
    }

    // Prefix-cache state files on disk (format in prefix_cache.hpp). Multimodal state carries its image hashes.
    virtual bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) {
        (void)path; (void)tokens;
        return false;
    }
    virtual bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) {
        (void)path; (void)out_tokens;
        return false;
    }
    virtual bool save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                                    const std::vector<uint64_t>& image_hashes) {
        return image_hashes.empty() ? save_state_to_file(path, tokens) : false;
    }
    virtual bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                                      std::vector<uint64_t>& out_image_hashes) {
        out_image_hashes.clear();
        return load_state_from_file(path, out_tokens);
    }

    // A save may finish writing its file on another thread. Wait for it before scanning or reusing cache_dir.
    virtual bool has_pending_save() const { return false; }
    virtual void wait_pending_save() {}

    // In-RAM state snapshot ring, for rolling back or forking a conversation without a disk load
    virtual bool save_ram_snapshot(const std::vector<int>& tokens,
                                   const std::vector<uint64_t>& image_hashes = {},
                                   int pin_priority = 0) {
        (void)tokens; (void)image_hashes; (void)pin_priority;
        return false;
    }
    virtual int restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                          std::vector<int>& out_tokens,
                                          const std::vector<uint64_t>& target_image_hashes = {},
                                          std::vector<uint64_t>* out_image_hashes = nullptr) {
        (void)target_tokens; (void)out_tokens; (void)target_image_hashes; (void)out_image_hashes;
        return 0;
    }
    virtual void clear_ram_snapshots() {}

    // Keep-warm ping for the GPU and ANE between turns. It does not change model state.
    virtual void keep_warm() {}

    // Optional prefill cancellation hook, polled between prefill chunks
    virtual void set_prefill_cancel_check(std::function<bool()> fn) { (void)fn; }
    virtual bool was_prefill_cancelled() const { return false; }

    // Optional: adds workspace or repository tokens to the suffix corpus used for speculative drafting
    virtual void add_suffix_corpus(const int* tokens, int n_tokens) { (void)tokens; (void)n_tokens; }

    // ---- Multi-sequence batching (B independent sequences, one model).
    // A model with seq_slots() == N keeps N independent sequence contexts (KV pages, recurrent/conv state, PLE history,
    // drafter state, position). Slot 0 is the default. seq_select(s) makes slot s the live sequence: every single-sequence
    // call above (forward, forward_greedy, forward_mtp_*, reset, rewind_to, position, snapshots, state files) then reads and
    // writes slot s only. Selecting is O(1) (no state copy) and must not be called while a call is in flight.
    virtual int seq_slots() const { return 1; }
    // Allocates up to n sequence slots (slot 0 always exists; extra slots start empty at position 0). Returns the
    // number of slots now available, which may be lower when the model or memory cannot hold n. Not while serving.
    virtual int set_seq_slots(int n) { (void)n; return 1; }
    virtual void seq_select(int slot) {
        if (slot != 0) throw std::out_of_range("seq_select: model has a single sequence slot");
    }
    virtual int seq_selected() const { return 0; }
    virtual int seq_position(int slot) const { return slot == 0 ? position() : 0; }

    // One batched decode step: feeds tokens[i] to sequence slots[i] (distinct slots, each with position() < ctx limit) for
    // i < n, as one forward pass whose weight reads are shared by the n rows, and advances each slot by one token.
    // Returns the logits of row i at out + i * info().vocab_size (shared buffer valid until the next call), and the GPU
    // argmax of each row into out_argmax[i] when out_argmax != nullptr. The selected slot is unchanged afterwards.
    // Models without batched decode return nullptr; callers then run the slots one after another.
    virtual bool supports_batched_decode() const { return false; }
    virtual const float* forward_batch(const int* slots, const int* tokens, int n, int* out_argmax = nullptr,
                                       StepStats* stats = nullptr) {
        (void)slots; (void)tokens; (void)n; (void)out_argmax; (void)stats;
        return nullptr;
    }

    // One batched speculative draft-and-verify round across n independent sequence slots in one shared target verify
    // pass. Same token/position semantics per slot as forward_mtp_greedy / forward_mtp_sampled: anchor_token and any
    // accepted drafts are committed into that slot's cache; out_tokens holds [accepted..., bonus/correction] (1..max_tokens),
    // with out_tokens.back() not yet fed into the slot. The selected slot is unchanged afterwards.
    struct BatchSpecItem {
        int slot = 0;
        int anchor_token = 0;
        int max_tokens = 1;
        Sampler* sampler = nullptr;
        std::vector<int> out_tokens;
        int accepted = 0;
        int drafted = 0;
        int pld_hits = 0;
    };
    virtual bool supports_batched_spec() const { return false; }
    virtual bool forward_batch_spec(BatchSpecItem* items, int n, StepStats* stats = nullptr) {
        (void)items; (void)n; (void)stats;
        return false;
    }
};

} // namespace mi
