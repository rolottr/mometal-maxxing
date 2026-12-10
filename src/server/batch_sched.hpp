// Multi-request scheduling for `mometal serve --max-batch N`: a pool of model sequence slots leased per request, and a
// gate that coalesces the one-token decode steps of concurrent requests into batched forward passes.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace mi {
class Sampler;
}

namespace mi::server_detail {

// Leases model sequence slots to requests. At most min(n_slots, limit()) slots are leased at once; further requests
// wait in FIFO order. A request prefers the free slot whose last prompt shares the longest prefix with its own, so a
// conversation's next turn tends to find its live state again.
class SlotPool {
public:
    explicit SlotPool(int n_slots = 1) { resize(n_slots); }

    void resize(int n_slots) {
        std::lock_guard<std::mutex> lk(mtx_);
        n_ = std::max(1, n_slots);
        busy_.assign(size_t(n_), false);
        lru_.assign(size_t(n_), 0);
        head_.assign(size_t(n_), {});
    }
    int size() const { return n_; }

    // Blocks until a slot is free under `limit` (re-read on every wake-up) or `cancelled()` is true (returns -1).
    int acquire(const std::vector<int>& prompt_hint, const std::function<int()>& limit,
                const std::function<bool()>& cancelled = nullptr) {
        std::unique_lock<std::mutex> lk(mtx_);
        const uint64_t ticket = next_ticket_++;
        ++queued_;
        for (;;) {
            const int lim = std::clamp(limit ? limit() : n_, 1, n_);
            if (ticket == serving_ticket_ && leased_ < lim) {
                const int s = pick_locked(prompt_hint);
                if (s >= 0) {
                    busy_[size_t(s)] = true;
                    ++leased_;
                    --queued_;
                    ++serving_ticket_;
                    lru_[size_t(s)] = ++tick_;
                    cv_.notify_all();
                    return s;
                }
            }
            if (cancelled && cancelled()) {
                --queued_;
                // Skip this ticket so later requests are not stuck behind it.
                cancelled_tickets_.push_back(ticket);
                advance_serving_locked();
                cv_.notify_all();
                return -1;
            }
            cv_.wait_for(lk, std::chrono::milliseconds(50));
            advance_serving_locked();
        }
    }

    // Non-blocking: a free slot or -1.
    int try_acquire(const std::vector<int>& prompt_hint, int limit) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (queued_ > 0 || leased_ >= std::clamp(limit, 1, n_)) return -1;
        const int s = pick_locked(prompt_hint);
        if (s < 0) return -1;
        busy_[size_t(s)] = true;
        ++leased_;
        lru_[size_t(s)] = ++tick_;
        return s;
    }

    void release(int slot, const std::vector<int>& last_prompt) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (slot < 0 || slot >= n_ || !busy_[size_t(slot)]) return;
        busy_[size_t(slot)] = false;
        --leased_;
        auto& h = head_[size_t(slot)];
        h.assign(last_prompt.begin(), last_prompt.begin() + std::min<size_t>(last_prompt.size(), kHead));
        lru_[size_t(slot)] = ++tick_;
        cv_.notify_all();
    }
    void wake() { cv_.notify_all(); }

    int leased() const { std::lock_guard<std::mutex> lk(mtx_); return leased_; }
    int queued() const { std::lock_guard<std::mutex> lk(mtx_); return queued_; }

private:
    static constexpr size_t kHead = 512;

    int pick_locked(const std::vector<int>& hint) const {
        int best = -1;
        size_t best_match = 0;
        uint64_t best_lru = 0;
        for (int s = 0; s < n_; ++s) {
            if (busy_[size_t(s)]) continue;
            const auto& h = head_[size_t(s)];
            size_t m = 0;
            while (m < h.size() && m < hint.size() && h[m] == hint[m]) ++m;
            // Longest prefix first, then the least recently used slot.
            if (best < 0 || m > best_match || (m == best_match && lru_[size_t(s)] < best_lru)) {
                best = s;
                best_match = m;
                best_lru = lru_[size_t(s)];
            }
        }
        return best;
    }
    void advance_serving_locked() {
        for (;;) {
            auto it = std::find(cancelled_tickets_.begin(), cancelled_tickets_.end(), serving_ticket_);
            if (it == cancelled_tickets_.end()) return;
            cancelled_tickets_.erase(it);
            ++serving_ticket_;
        }
    }

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    int n_ = 1;
    int leased_ = 0;
    int queued_ = 0;
    uint64_t tick_ = 0;
    uint64_t next_ticket_ = 0, serving_ticket_ = 0;
    std::vector<uint64_t> cancelled_tickets_;
    std::vector<bool> busy_;
    std::vector<uint64_t> lru_;
    std::vector<std::vector<int>> head_;
};

// One request's decode step handed to the gate. `token` is fed to sequence `slot`; the leader fills `out_token`
// (single-token step) or `out_tokens` (multi-token batched speculative round) or `error`.
struct BatchSubmission {
    int slot = 0;
    int token = 0;
    int max_tokens = 1;       // upper bound on tokens to emit in this round (allows batched speculation when >= 2)
    Sampler* sampler = nullptr; // nullptr when greedy; used by leader while caller blocks in step()
    // Picks the next token from this row's logits (nullptr: take the GPU argmax). Called by the leader thread while
    // the submitting thread is blocked in step(), so it may use that request's sampler without locking.
    std::function<int(const float* logits, int vocab)> pick;
    int out_token = -1;
    std::vector<int> out_tokens;
    int committed_tokens = 0; // how many tokens (anchor + accepted drafts) were committed into slot's cache
    int new_pos = 0;
    int accepted = 0;
    int drafted = 0;
    int pld_hits = 0;
    std::string error;
    bool done = false;
};

// Coalesces concurrent decode steps. Each decoding request calls step() without holding the model lock; one caller
// becomes the leader, waits up to `gather` for the other active decoders to submit, takes up to max_rows submissions
// (distinct slots), and runs `run_batch` on them under the model lock. Everyone returns once their own row is done.
class BatchGate {
public:
    using RunBatch = std::function<void(std::vector<BatchSubmission*>&)>;

    // RAII registration of a request as an active decoder (used to size the gather).
    class DecoderScope {
    public:
        explicit DecoderScope(BatchGate& g) : g_(g) { g_.decoders_.fetch_add(1, std::memory_order_acq_rel); g_.cv_.notify_all(); }
        ~DecoderScope() { g_.decoders_.fetch_sub(1, std::memory_order_acq_rel); g_.cv_.notify_all(); }
        DecoderScope(const DecoderScope&) = delete;
        DecoderScope& operator=(const DecoderScope&) = delete;
    private:
        BatchGate& g_;
    };

    int decoders() const { return decoders_.load(std::memory_order_acquire); }
    int last_batch_size() const { return last_n_.load(std::memory_order_relaxed); }

    void step(BatchSubmission& sub, std::mutex& model_mtx, int max_rows, std::chrono::microseconds gather,
              const RunBatch& run_batch) {
        std::unique_lock<std::mutex> lk(mtx_);
        pending_.push_back(&sub);
        cv_.notify_all();
        while (!sub.done) {
            if (leader_) {
                cv_.wait(lk);
                continue;
            }
            leader_ = true;
            const auto deadline = std::chrono::steady_clock::now() + gather;
            for (;;) {
                const int want = std::clamp(decoders(), 1, std::max(1, max_rows));
                if (int(pending_.size()) >= want) break;
                if (cv_.wait_until(lk, deadline) == std::cv_status::timeout) break;
            }
            const size_t n = std::min(pending_.size(), size_t(std::max(1, max_rows)));
            std::vector<BatchSubmission*> take(pending_.begin(), pending_.begin() + long(n));
            pending_.erase(pending_.begin(), pending_.begin() + long(n));
            lk.unlock();
            try {
                std::lock_guard<std::mutex> ml(model_mtx);
                run_batch(take);
            } catch (const std::exception& e) {
                for (auto* t : take)
                    if (t->error.empty() && t->out_token < 0) t->error = e.what();
            } catch (...) {
                for (auto* t : take)
                    if (t->error.empty() && t->out_token < 0) t->error = "batched decode step failed";
            }
            last_n_.store(int(n), std::memory_order_relaxed);
            lk.lock();
            for (auto* t : take) t->done = true;
            leader_ = false;
            cv_.notify_all();
        }
    }

private:
    std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<BatchSubmission*> pending_;
    bool leader_ = false;
    std::atomic<int> decoders_{0};
    std::atomic<int> last_n_{0};
};

}  // namespace mi::server_detail
