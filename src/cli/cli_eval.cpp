// CLI evaluation & benchmarking commands: verify, eval-ppl, bench (100% pure C++20).

#include "cli.hpp"
#include "prefix_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mi {

// mometal verify: one forward pass over the given token IDs; prints the top logits as JSON.
int Cli::verify() {
    const ModelInfo& info = model->info();
    {
        ScopedAutoreleasePool arp;
        std::vector<int> ids = parse_csv_ints(tokens_csv);
        if (ids.empty()) {
            std::fprintf(stderr, "Error: --tokens 1,2,3 required for verify\n");
            return 1;
        }
        for (int id : ids) {
            if (id < 0 || id >= info.vocab_size) {
                std::fprintf(stderr, "Error: token ID %d out of range [0, %d)\n", id, info.vocab_size);
                return 1;
            }
        }
        StepStats st{};
        int gpu_argmax = -1;
        const float* logits = model->forward(ids.data(), static_cast<int>(ids.size()), &gpu_argmax, &st);
        int V = info.vocab_size;

        std::vector<std::pair<float, int>> top;
        top.reserve(V);
        for (int i = 0; i < V; ++i) top.emplace_back(logits[i], i);
        int k = std::min(top_verify, V);
        std::partial_sort(top.begin(), top.begin() + k, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        std::printf("{\"arch\":\"%s\",\"gpu_ms\":%.3f,\"gpu_argmax\":%d,\"top\":[",
                    info.arch.c_str(), st.gpu_ms, gpu_argmax);
        for (int i = 0; i < k; ++i) {
            if (i) std::printf(",");
            std::printf("[%d,%.6f]", top[i].second, top[i].first);
        }
        std::printf("]}\n");
        return 0;
    }
}

// mometal eval-ppl: perplexity over tokenized passages, optionally against saved reference distributions.
int Cli::eval_ppl() {
    const ModelInfo& info = model->info();
    {
        ScopedAutoreleasePool arp;
        if (tokens_file.empty()) {
            std::fprintf(stderr, "Error: --tokens-file <path> required for eval-ppl\n");
            return 1;
        }
        std::ifstream tf(tokens_file);
        if (!tf) throw std::runtime_error("Cannot open tokens file: " + tokens_file);
        std::vector<std::vector<int>> passages;
        std::string line;
        while (std::getline(tf, line)) {
            auto ids = parse_csv_ints(line);
            for (int id : ids) {
                if (id < 0 || id >= info.vocab_size) {
                    throw std::runtime_error("Token ID " + std::to_string(id) +
                                             " out of range [0, " + std::to_string(info.vocab_size) + ") in " + tokens_file);
                }
            }
            if (static_cast<int>(ids.size()) > eval_prefix_len + 1) passages.push_back(std::move(ids));
        }
        constexpr int TOPK = 256;
        struct RefEntry {
            int32_t top5[5];
            float p_tail;
            int32_t ids[TOPK];
            float probs[TOPK];
        };
        std::ofstream ref_out;
        if (!save_ref_path.empty()) {
            ref_out.open(save_ref_path, std::ios::binary);
            if (!ref_out) throw std::runtime_error("Cannot open --save-ref: " + save_ref_path);
        }
        std::ifstream ref_in;
        if (!eval_ref_path.empty()) {
            ref_in.open(eval_ref_path, std::ios::binary);
            if (!ref_in) throw std::runtime_error("Cannot open --eval-ref: " + eval_ref_path);
        }

        const int V = info.vocab_size;
        std::vector<std::pair<float, int>> scratch(V);
        double total_nll = 0.0;
        double total_kl = 0.0;
        std::vector<double> kl_vals;
        int64_t total_scored = 0;
        int64_t top1_match = 0;
        int64_t top5_match = 0;
        int64_t argmax_in_ref5 = 0;

        auto score_logits = [&](const float* logits, int target_tok) {
            float max_l = -std::numeric_limits<float>::infinity();
            int argmax_id = -1;
            for (int v = 0; v < V; ++v) {
                if (!std::isfinite(logits[v])) {
                    throw std::runtime_error("eval-ppl: non-finite logit (NaN/Inf) at vocab index " + std::to_string(v));
                }
                if (logits[v] > max_l) { max_l = logits[v]; argmax_id = v; }
            }
            double sum_exp = 0.0;
            for (int v = 0; v < V; ++v) sum_exp += std::exp(static_cast<double>(logits[v] - max_l));
            double lse = static_cast<double>(max_l) + std::log(sum_exp);
            if (!std::isfinite(lse)) {
                throw std::runtime_error("eval-ppl: non-finite log-sum-exp");
            }
            double nll = lse - static_cast<double>(logits[target_tok]);
            if (!std::isfinite(nll)) {
                throw std::runtime_error("eval-ppl: non-finite NLL");
            }
            total_nll += nll;
            ++total_scored;

            if (ref_out.is_open()) {
                const int topk_eff = std::min(TOPK, V);
                for (int v = 0; v < V; ++v) scratch[v] = {logits[v], v};
                std::partial_sort(scratch.begin(), scratch.begin() + topk_eff, scratch.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                RefEntry e{};
                for (int i = 0; i < std::min(5, topk_eff); ++i) e.top5[i] = scratch[i].second;
                double p_sum = 0.0;
                for (int i = 0; i < topk_eff; ++i) {
                    e.ids[i] = scratch[i].second;
                    double p = std::exp(static_cast<double>(scratch[i].first) - lse);
                    e.probs[i] = static_cast<float>(p);
                    p_sum += p;
                }
                e.p_tail = static_cast<float>(std::max(1e-12, 1.0 - p_sum));
                ref_out.write(reinterpret_cast<const char*>(&e), sizeof(e));
            }
            if (ref_in.is_open()) {
                RefEntry r{};
                if (!ref_in.read(reinterpret_cast<char*>(&r), sizeof(r))) {
                    throw std::runtime_error("Ref file ended early");
                }
                for (int i = 0; i < 5; ++i) {
                    if (r.top5[i] < 0 || r.top5[i] >= V) {
                        throw std::runtime_error("Ref file top5 token ID out of range for model vocab_size");
                    }
                }
                for (int i = 0; i < TOPK; ++i) {
                    if (r.ids[i] < 0 || r.ids[i] >= V) {
                        throw std::runtime_error("Ref file candidate token ID out of range for model vocab_size");
                    }
                }
                if (argmax_id == r.top5[0]) ++top1_match;
                for (int i = 0; i < 5; ++i) {
                    if (argmax_id == r.top5[i]) { ++argmax_in_ref5; break; }
                }
                int better = 0;
                float r0_l = logits[r.top5[0]];
                if (!std::isfinite(r0_l)) {
                    throw std::runtime_error("eval-ppl: non-finite reference top-1 logit");
                }
                for (int v = 0; v < V; ++v) if (logits[v] > r0_l) { if (++better >= 5) break; }
                if (better < 5) ++top5_match;

                double kl = 0.0;
                double q_sum = 0.0;
                for (int i = 0; i < TOPK; ++i) {
                    double p = static_cast<double>(r.probs[i]);
                    double log_q = static_cast<double>(logits[r.ids[i]]) - lse;
                    q_sum += std::exp(log_q);
                    if (p > 1e-12) kl += p * (std::log(p) - log_q);
                }
                double q_tail = std::max(1e-12, 1.0 - q_sum);
                double p_tail = static_cast<double>(r.p_tail);
                if (p_tail > 1e-12) kl += p_tail * (std::log(p_tail) - std::log(q_tail));
                if (!std::isfinite(kl)) {
                    throw std::runtime_error("eval-ppl: non-finite KL divergence");
                }
                kl = std::max(0.0, kl);
                total_kl += kl;
                kl_vals.push_back(kl);
            }
        };

        auto t0 = std::chrono::steady_clock::now();
        for (size_t pi = 0; pi < passages.size(); ++pi) {
            {
                ScopedAutoreleasePool arp_pass;
                const auto& ids = passages[pi];
                model->reset();
                const float* lg = model->forward(ids.data(), eval_prefix_len);
                score_logits(lg, ids[eval_prefix_len]);
                const char* ch_env = std::getenv("MOMETAL_EVAL_CHUNK");
                const size_t chunk = ch_env ? static_cast<size_t>(std::max(1, std::atoi(ch_env))) : 1u;
                for (size_t pos = static_cast<size_t>(eval_prefix_len); pos + chunk < ids.size(); pos += chunk) {
                    lg = model->forward(ids.data() + pos, static_cast<int>(chunk));
                    score_logits(lg, ids[pos + chunk]);
                }
                std::fprintf(stderr, "[eval-ppl] passage %zu/%zu done | running ppl=%.4f\n",
                             pi + 1, passages.size(), std::exp(total_nll / std::max<int64_t>(1, total_scored)));
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double ppl = std::exp(total_nll / std::max<int64_t>(1, total_scored));
        double mean_kl = kl_vals.empty() ? 0.0 : (total_kl / kl_vals.size());
        double med_kl = 0.0;
        if (!kl_vals.empty()) {
            std::sort(kl_vals.begin(), kl_vals.end());
            med_kl = kl_vals[kl_vals.size() / 2];
        }
        std::printf(
            "{\"passages\":%zu,\"scored_tokens\":%lld,\"mean_nll\":%.6f,\"ppl\":%.4f,\"elapsed_s\":%.2f",
            passages.size(), static_cast<long long>(total_scored),
            total_nll / std::max<int64_t>(1, total_scored), ppl, dt);
        if (!kl_vals.empty()) {
            std::printf(
                ",\"mean_kl\":%.3e,\"median_kl\":%.3e,\"top1_agree_pct\":%.2f,\"ref_top1_in_top5_pct\":%.2f,\"argmax_in_ref_top5_pct\":%.2f",
                mean_kl, med_kl,
                100.0 * top1_match / total_scored,
                100.0 * top5_match / total_scored,
                100.0 * argmax_in_ref5 / total_scored);
        }
        std::printf("}\n");
        return 0;
    }
}

// mometal bench: prefill and decode throughput on a tokenized or synthetic prompt.
int Cli::bench() {
    const ModelInfo& info = model->info();
    {
        ScopedAutoreleasePool arp;
        const int img_tok = model->image_token_id();
        auto build_synthetic_prompt = [&](int target_len) -> std::vector<int> {
            int safe_lo = std::min(256, std::max(0, info.vocab_size - 1));
            int safe_hi = std::min(std::max(safe_lo + 1, info.vocab_size - 256), 32768);
            if (safe_hi <= safe_lo) {
                safe_lo = 0;
                safe_hi = std::max(1, info.vocab_size);
            }
            const uint32_t safe_span = static_cast<uint32_t>(safe_hi - safe_lo);
            std::vector<int> out(static_cast<size_t>(target_len));
            uint64_t rng = 0x9E3779B97F4A7C15ull;
            for (int i = 0; i < target_len; ++i) {
                int tid = safe_lo;
                for (int attempt = 0; attempt < 16; ++attempt) {
                    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                    int cand = safe_lo + static_cast<int>((rng >> 33) % safe_span);
                    if (cand != img_tok && !is_eos_token(cand, info.eos_token_ids)) {
                        tid = cand;
                        break;
                    }
                }
                out[static_cast<size_t>(i)] = tid;
            }
            return out;
        };

        bool tok_ok = false;
        if (!bench_synthetic) {
            try {
                if (tok_thread.joinable()) tok_thread.join();
                if (tok_err) std::rethrow_exception(tok_err);
                if (!tok_started) {
                    tok.load(model_dir, info.arch);
                }
                if (tok.vocab_size() > 0) {
                    tok_ok = true;
                }
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[mometal] Warning: tokenizer unavailable for bench (%s); falling back to synthetic prompt.\n",
                             ex.what());
            }
        }
        if (!suffix_dirs.empty() && tok_ok) index_suffix_dirs();

        // Finds the tokens the chat template puts before and after the user text, when !raw_prompt.
        auto compute_chat_frame = [&](std::vector<int>& prefix_frame, std::vector<int>& suffix_frame) -> bool {
            if (raw_prompt || !tok_ok) return false;
            std::vector<ChatMessage> m_empty;
            std::vector<ChatMessage> m_probe;
            if (!system_prompt.empty()) {
                m_empty.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
                m_probe.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
            }
            m_empty.push_back(ChatMessage{"user", "", {}, {}, {}, {}, {}});
            m_probe.push_back(ChatMessage{"user", "MOMETAL_BENCH_FRAME_SPLIT_99173", {}, {}, {}, {}, {}});
            std::vector<int> e_ids = tok.encode_chat_template(m_empty, true, effort);
            std::vector<int> p_ids = tok.encode_chat_template(m_probe, true, effort);
            size_t lcp = 0;
            while (lcp < e_ids.size() && lcp < p_ids.size() && e_ids[lcp] == p_ids[lcp]) ++lcp;
            size_t lcs = 0;
            while (lcs < (e_ids.size() - lcp) && lcs < (p_ids.size() - lcp) &&
                   e_ids[e_ids.size() - 1 - lcs] == p_ids[p_ids.size() - 1 - lcs]) {
                ++lcs;
            }
            if (lcp + lcs != e_ids.size()) return false;
            prefix_frame.assign(e_ids.begin(), e_ids.begin() + static_cast<std::ptrdiff_t>(lcp));
            suffix_frame.assign(e_ids.end() - static_cast<std::ptrdiff_t>(lcs), e_ids.end());
            return true;
        };

        std::vector<int> bench_prompt;
        const char* prompt_mode = "synthetic";

        if (bench_synthetic) {
            bench_prompt = build_synthetic_prompt(prompt_tokens_bench);
            prompt_mode = "synthetic";
        } else if (tok_ok && !prompt.empty()) {
            prompt_mode = "custom";
            std::vector<int> prefix_frame, suffix_frame;
            const bool use_frame = compute_chat_frame(prefix_frame, suffix_frame);
            std::vector<int> user_ids = tok.encode(prompt, raw_prompt);
            if (!prompt_tokens_bench_explicit) {
                if (use_frame) {
                    bench_prompt.reserve(prefix_frame.size() + user_ids.size() + suffix_frame.size());
                    bench_prompt.insert(bench_prompt.end(), prefix_frame.begin(), prefix_frame.end());
                    bench_prompt.insert(bench_prompt.end(), user_ids.begin(), user_ids.end());
                    bench_prompt.insert(bench_prompt.end(), suffix_frame.begin(), suffix_frame.end());
                } else {
                    bench_prompt = std::move(user_ids);
                }
                if (!bench_prompt.empty()) {
                    prompt_tokens_bench = static_cast<int>(bench_prompt.size());
                }
            } else {
                const size_t target = static_cast<size_t>(prompt_tokens_bench);
                const size_t frame_len = use_frame ? (prefix_frame.size() + suffix_frame.size()) : 0u;
                if (use_frame && target > frame_len) {
                    const size_t body_budget = target - frame_len;
                    std::vector<int> body_ids;
                    body_ids.reserve(body_budget + 64u);
                    if (user_ids.size() >= body_budget) {
                        body_ids.assign(user_ids.begin(), user_ids.begin() + static_cast<std::ptrdiff_t>(body_budget));
                    } else {
                        int sec = 1;
                        while (body_ids.size() + user_ids.size() < body_budget) {
                            std::string hdr = "[Context Section " + std::to_string(sec++) + "]\n" + prompt + "\n\n";
                            auto seg = tok.encode(hdr, false);
                            if (seg.empty()) break;
                            body_ids.insert(body_ids.end(), seg.begin(), seg.end());
                        }
                        if (body_ids.size() + user_ids.size() > body_budget) {
                            body_ids.resize(body_budget - user_ids.size());
                        }
                        body_ids.insert(body_ids.end(), user_ids.begin(), user_ids.end());
                    }
                    bench_prompt.reserve(target);
                    bench_prompt.insert(bench_prompt.end(), prefix_frame.begin(), prefix_frame.end());
                    bench_prompt.insert(bench_prompt.end(), body_ids.begin(), body_ids.end());
                    bench_prompt.insert(bench_prompt.end(), suffix_frame.begin(), suffix_frame.end());
                } else {
                    int sec = 1;
                    bench_prompt = user_ids;
                    while (bench_prompt.size() < target) {
                        std::string hdr = "\n\n[Section " + std::to_string(sec++) + "]\n" + prompt;
                        auto seg = tok.encode(hdr, raw_prompt);
                        if (seg.empty()) break;
                        bench_prompt.insert(bench_prompt.end(), seg.begin(), seg.end());
                    }
                    if (bench_prompt.size() > target) bench_prompt.resize(target);
                }
            }
        } else if (tok_ok) {
            prompt_mode = "realistic";
            static const char* kTopics[] = {
                "Metal GPU memory hierarchy relies on Apple Silicon unified memory so command buffers avoid host-to-device PCIe copies, yet threadgroup SRAM remains strictly capped at 32 KiB per core. Tiled simdgroup_matrix MMA kernels stage quantized weights and activations into registers to keep ALU pipelines saturated while minimizing SLC bandwidth pressure.",
                "TCP congestion control has evolved from loss-based AIMD schemes like Reno and CUBIC toward bottleneck bandwidth and round-trip propagation estimators such as BBR. By pacing packet bursts against measured delivery rate and honoring ECN marks before tail drops occur, modern stacks avoid bufferbloat across high-BDP paths.",
                "Concurrent B+ tree indexes balance read scalability against structural modification safety using optimistic lock coupling and versioned node headers. Readers validate per-node sequence numbers after binary search, falling back to latch crabbing or blink-tree right-sibling traversal only when a concurrent split invalidates their snapshot.",
                "LLVM greedy register allocation prioritizes hot live ranges by spill weight, splitting intervals across loop boundaries and rematerializing cheap constants rather than spilling to stack slots. Coalescing eliminates redundant copies before physical register assignment while preserving ABI callee-saved constraints.",
                "Raft consensus guarantees state-machine safety through monotonic term numbers, leader completeness, and the log-matching property across quorum majorities. Joint consensus prevents split-brain during cluster reconfiguration, while log compaction snapshots bound recovery time after prolonged node partitions.",
                "Virtual memory subsystems translate virtual addresses through multi-level radix page tables cached inside L1/L2 TLBs, amortizing page-walk latency with superpages. Copy-on-write fork faults defer physical duplication until mutation, whereas cross-core page reclamation requires synchronized TLB shootdown IPIs.",
                "TLS 1.3 eliminates legacy cipher suites and shrinks connection establishment to one round trip via ephemeral ECDHE key shares and HKDF-Expand-Label derivation. Authenticated encryption protects record headers and payloads, while optional 0-RTT early data requires application-level replay guards.",
                "ARM64 NEON vectorization exploits 128-bit SIMD lanes and dual-issue load-pair instructions to unpack low-bit quantized weights into half-precision registers without branch divergence. Aligning memory strides to cache-line multiples prevents cross-line splits and maintains steady prefetch stream efficiency.",
                "NVMe storage controllers replace single legacy command locks with lockless per-core submission and completion ring queues mapped directly over PCIe BARs. Pairing MSI-X interrupt steering with polled io_uring submission reduces syscall overhead and sustains high IOPS under mixed random workloads.",
                "Low-pause tracing garbage collectors combine tri-color object marking with snapshot-at-the-beginning write barriers so mutator threads allocate concurrently with background sweeping. Generational card tables localize young-generation root scanning and keep tail latency within strict millisecond budgets.",
                "Log-structured merge trees convert random key-value mutations into sequential appends across write-ahead logs and sorted memtables flushed to immutable SSTables. Leveled compaction trades background write amplification for bounded space overhead, while per-table Bloom filters eliminate needless point-lookup disk reads.",
                "HTTP/3 runs atop QUIC over UDP to multiplex independent request streams without TCP head-of-line blocking when a single datagram is lost. Connection identifiers decouple transport sessions from source IP tuples, enabling seamless NAT rebinding and mobile network handover with integrated TLS 1.3 encryption.",
                "Lock-free single-producer single-consumer ring buffers achieve wait-free throughput using power-of-two masking, acquire-release atomic indices, and cache-line padding to prevent false sharing. Batching index publication amortizes memory-fence cost while preserving strict FIFO ordering across cores.",
                "Modern out-of-order CPU cores pair TAGE indirect branch predictors with deep reorder buffers to keep execution units fed past control hazards. Store-to-load forwarding bypasses L1 cache latency for matching addresses, whereas branch mispredictions flush speculative instructions and stall retirement.",
                "Mach-O and ELF dynamic linkers resolve cross-library symbols through indirect stub tables, chained fixups, and lazy binding metadata parsed at process launch. Whole-program ThinLTO enables cross-module inlining and dead-strip elimination while keeping incremental rebuild times bounded.",
                "Database multi-version concurrency control lets read-only transactions inspect consistent historical snapshots without blocking concurrent writers via undo chains and visibility horizons. Serializable snapshot isolation tracks anti-dependency read-write edges to abort subtle write-skew anomalies before commit.",
                "FlashAttention fuses matrix multiplication, online softmax rescaling, and value accumulation inside SRAM tiles so intermediate attention score matrices never materialize in device DRAM. Skipping upper-triangular causal blocks halves compute on autoregressive prefills and scales linearly in memory with sequence length.",
                "Distributed observability pipelines propagate W3C traceparent spans across RPC boundaries to reconstruct end-to-end critical paths across microservices. Tail-based sampling retains anomalous latency spikes and error traces while HDR histograms summarize sub-millisecond percentile distributions in fixed memory."
            };
            static const char* kFocusClauses[] = {
                "Audit focus: evaluate worst-case p99 tail latency, contention hotspots, and cache-line coherence traffic under bursty load.",
                "Design review: verify forward progress guarantees, deterministic failure recovery, and bounded working-set memory growth.",
                "Profiling check: measure stall cycles from memory stalls versus compute saturation and confirm zero silent precision drift.",
                "Operations note: validate graceful degradation under thermal throttling, partial I/O errors, and abrupt client disconnects.",
                "Throughput analysis: compare batch-size scaling curves, DMA alignment boundaries, and amortization of synchronization barriers.",
                "Correctness invariant: ensure atomic state transitions survive preemption, rollback, and concurrent replay without corruption.",
                "Capacity planning: bound page-table overhead, descriptor ring utilization, and background compaction I/O bandwidth.",
                "Verification plan: exercise boundary sizes, non-power-of-two alignments, and deterministic seed reproducibility."
            };
            constexpr size_t kNumTopics = sizeof(kTopics) / sizeof(kTopics[0]);
            constexpr size_t kNumClauses = sizeof(kFocusClauses) / sizeof(kFocusClauses[0]);

            const std::string ending_q =
                "\n\nWrite a clean, complete C++20 SPSC ring buffer template with power-of-two capacity, "
                "cache-line padding, acquire/release atomics, and brief inline comments explaining the memory ordering.";

            std::vector<int> prefix_frame, suffix_frame;
            const bool use_frame = compute_chat_frame(prefix_frame, suffix_frame);
            std::vector<int> q_ids = tok.encode(ending_q, false);
            const size_t target = static_cast<size_t>(prompt_tokens_bench);
            const size_t frame_len = use_frame ? (prefix_frame.size() + suffix_frame.size()) : 0u;

            auto make_section_text = [&](size_t sec) -> std::string {
                const size_t t_idx = sec % kNumTopics;
                const size_t cycle = sec / kNumTopics;
                const size_t c_idx = (cycle + (sec * 3u)) % kNumClauses;
                const uint32_t shard = static_cast<uint32_t>((sec * 29u + 7u) % 997u);
                const uint32_t lat_us = static_cast<uint32_t>(45u + ((sec * 37u) % 850u));
                const uint32_t qdepth = static_cast<uint32_t>(16u + ((sec * 13u) % 240u));
                const uint32_t cap_kib = static_cast<uint32_t>(64u + ((sec * 53u) % 4032u));
                std::string s = "### Systems Note " + std::to_string(sec + 1) +
                    " (rev " + std::to_string(cycle + 1) + "." + std::to_string(shard) +
                    ", target=" + std::to_string(lat_us) + "us, queue=" + std::to_string(qdepth) +
                    ", buf=" + std::to_string(cap_kib) + "KiB)\n";
                s += kTopics[t_idx];
                if (cycle > 0 || sec >= 4) {
                    s += " ";
                    s += kFocusClauses[c_idx];
                }
                s += "\n\n";
                return s;
            };

            if (use_frame && target > frame_len) {
                const size_t body_budget = target - frame_len;
                std::vector<int> body_ids;
                body_ids.reserve(body_budget + 128u);
                if (body_budget <= q_ids.size()) {
                    body_ids.assign(q_ids.begin(), q_ids.begin() + static_cast<std::ptrdiff_t>(body_budget));
                } else {
                    const size_t ctx_budget = body_budget - q_ids.size();
                    size_t sec = 0;
                    while (body_ids.size() < ctx_budget) {
                        auto seg = tok.encode(make_section_text(sec++), false);
                        if (seg.empty()) break;
                        for (int tid : seg) {
                            if (tid != img_tok && !is_eos_token(tid, info.eos_token_ids)) {
                                body_ids.push_back(tid);
                                if (body_ids.size() >= ctx_budget) break;
                            }
                        }
                    }
                    if (body_ids.size() > ctx_budget) body_ids.resize(ctx_budget);
                    body_ids.insert(body_ids.end(), q_ids.begin(), q_ids.end());
                }
                bench_prompt.reserve(target);
                bench_prompt.insert(bench_prompt.end(), prefix_frame.begin(), prefix_frame.end());
                bench_prompt.insert(bench_prompt.end(), body_ids.begin(), body_ids.end());
                bench_prompt.insert(bench_prompt.end(), suffix_frame.begin(), suffix_frame.end());
            } else {
                size_t sec = 0;
                bench_prompt.reserve(target + 128u);
                while (bench_prompt.size() < target) {
                    auto seg = tok.encode(make_section_text(sec++), false);
                    if (seg.empty()) break;
                    for (int tid : seg) {
                        if (tid != img_tok && !is_eos_token(tid, info.eos_token_ids)) {
                            bench_prompt.push_back(tid);
                            if (bench_prompt.size() >= target) break;
                        }
                    }
                }
                if (bench_prompt.size() > target) bench_prompt.resize(target);
            }
        }

        // Use a synthetic prompt only if tokenization failed or gave fewer than 2 tokens for a target >= 2.
        if (bench_prompt.empty() || (prompt_tokens_bench >= 2 && bench_prompt.size() < 2)) {
            bench_prompt = build_synthetic_prompt(prompt_tokens_bench);
            prompt_mode = "synthetic";
        }
        const int bench_prompt_len = static_cast<int>(bench_prompt.size());
        if (bench_prompt_len + gen_tokens_bench > info.max_seq_len) {
            std::fprintf(stderr, "Error: prompt length (%d) + --gen-tokens (%d) exceeds --max-seq (%d).\n",
                         bench_prompt_len, gen_tokens_bench, info.max_seq_len);
            return 1;
        }
        model->forward_greedy(bench_prompt[0]);
        model->reset();

        Sampler sampler(sc);
        const bool use_greedy = sampler.is_greedy();
        if (!use_greedy) {
            for (int id : bench_prompt) sampler.observe(id);
        }

        StepStats pf{};
        int tok_id = 0;
        if (use_greedy) {
            model->forward(bench_prompt.data(), bench_prompt_len, &tok_id, &pf);
        } else {
            const float* logits = model->forward(bench_prompt.data(), bench_prompt_len, nullptr, &pf);
            tok_id = sampler.sample(logits, info.vocab_size);
        }
        double pf_tps = (pf.gpu_ms > 0.0) ? (bench_prompt.size() / (pf.gpu_ms / 1000.0)) : 0.0;

        auto t0 = std::chrono::steady_clock::now();
        double min_ms = 1e9, max_ms = 0.0;
        int emitted = 0, rounds = 0, total_acc = 0, total_dft = 0;
        if (use_greedy) {
            if (model->has_mtp()) {
                std::vector<int> batch;
                while (emitted < gen_tokens_bench && model->position() < info.max_seq_len) {
                    model->set_max_spec_tokens(gen_tokens_bench - emitted);
                    batch.clear();
                    StepStats ds{};
                    model->forward_mtp_greedy(tok_id, batch, &ds);
                    if (batch.empty()) break;
                    tok_id = batch.back();
                    emitted += static_cast<int>(batch.size());
                    total_acc += ds.mtp_accepted;
                    total_dft += ds.mtp_drafted;
                    ++rounds;
                    min_ms = std::min(min_ms, ds.gpu_ms);
                    max_ms = std::max(max_ms, ds.gpu_ms);
                }
                model->set_max_spec_tokens(0);
            } else {
                for (int i = 0; i < gen_tokens_bench && model->position() < info.max_seq_len; ++i) {
                    StepStats ds{};
                    tok_id = model->forward_greedy(tok_id, &ds);
                    ++emitted;
                    ++rounds;
                    min_ms = std::min(min_ms, ds.gpu_ms);
                    max_ms = std::max(max_ms, ds.gpu_ms);
                }
            }
        } else if (model->supports_mtp_sampled()) {
            std::vector<int> batch;
            while (emitted < gen_tokens_bench && model->position() < info.max_seq_len) {
                sampler.observe(tok_id);
                model->set_max_spec_tokens(gen_tokens_bench - emitted);
                batch.clear();
                StepStats ds{};
                model->forward_mtp_sampled(tok_id, sampler, batch, &ds);
                if (batch.empty()) break;
                tok_id = batch.back();
                emitted += static_cast<int>(batch.size());
                total_acc += ds.mtp_accepted;
                total_dft += ds.mtp_drafted;
                ++rounds;
                min_ms = std::min(min_ms, ds.gpu_ms);
                max_ms = std::max(max_ms, ds.gpu_ms);
            }
            model->set_max_spec_tokens(0);
        } else {
            for (int i = 0; i < gen_tokens_bench && model->position() < info.max_seq_len; ++i) {
                sampler.observe(tok_id);
                StepStats ds{};
                const float* lg = model->forward(&tok_id, 1, nullptr, &ds);
                tok_id = sampler.sample(lg, info.vocab_size);
                ++emitted;
                ++rounds;
                min_ms = std::min(min_ms, ds.gpu_ms);
                max_ms = std::max(max_ms, ds.gpu_ms);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double dec_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double dec_tps = (dec_ms > 0.0) ? (emitted / (dec_ms / 1000.0)) : 0.0;

        std::printf(
            "Benchmark (%s, %s)\n"
            "  Prompt:  %d tok (%s)\n"
            "  Memory:  weights=%.2f GB (mmap) | cache+spec=%.2f GB\n"
            "  Load:    %.1f ms\n"
            "  Prefill: %d tok in %.1f ms (%.1f tok/s)\n"
            "  Decode:  %d tok in %.1f ms (%.2f tok/s | avg %.2f ms/tok | min %.2f ms/rnd | max %.2f ms/rnd)\n",
            info.arch.c_str(), info.quant_desc.c_str(),
            bench_prompt_len, prompt_mode,
            info.mapped_weight_bytes / (1024.0 * 1024.0 * 1024.0),
            info.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0),
            info.load_time_ms,
            bench_prompt_len, pf.gpu_ms, pf_tps,
            emitted, dec_ms, dec_tps, dec_ms / std::max(1, emitted),
            (rounds > 0 ? min_ms : 0.0), max_ms
        );
        if (total_dft > 0) {
            std::printf(
                "  Spec:    accepted=%d/%d (%.1f%%) | %.2f tok/round (%d rounds)\n",
                total_acc, total_dft, 100.0 * total_acc / total_dft,
                static_cast<double>(emitted) / std::max(1, rounds), rounds
            );
        }
        if (!use_greedy) {
            std::printf(
                "  Sampler: temp=%.2f | top_k=%d | top_p=%.2f | presence=%.2f | seed=%llu\n",
                sc.temperature, sc.top_k, sc.top_p, sc.presence_penalty,
                static_cast<unsigned long long>(sc.seed)
            );
        }

        if (!cache_dir.empty() && bench_prompt.size() >= 2) {
            PrefixCacheManager pcm(cache_dir, cache_max_bytes);
            model->reset();
            std::vector<int> prefix(bench_prompt.begin(), bench_prompt.end() - 1);
            model->forward(prefix.data(), static_cast<int>(prefix.size()));
            auto ts0 = std::chrono::steady_clock::now();
            pcm.save(*model, prefix);
            auto ts1 = std::chrono::steady_clock::now();
            double save_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

            model->reset();
            std::vector<int> restored;
            auto tr0 = std::chrono::steady_clock::now();
            int n_rest = pcm.try_restore(*model, bench_prompt, restored);
            auto tr1 = std::chrono::steady_clock::now();
            double rest_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
            StepStats tail_st{};
            int tail_tok = 0;
            model->forward(bench_prompt.data() + n_rest, static_cast<int>(bench_prompt.size()) - n_rest, &tail_tok, &tail_st);
            std::printf(
                "  Cache:   saved %zu tok in %.1f ms | restored %d tok in %.1f ms + 1-tok %.1f ms = %.1f ms cached TTFT\n",
                prefix.size(), save_ms, n_rest, rest_ms, tail_st.gpu_ms, rest_ms + tail_st.gpu_ms
            );
        }
        return 0;
    }
}

} // namespace mi
