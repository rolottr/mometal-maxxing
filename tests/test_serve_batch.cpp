// Host test for the serve scheduler and engine HTTP API: engine_api (info JSON, config validation, all-or-nothing),
// SlotPool (limits, FIFO, prefix affinity) and BatchGate (coalescing, isolation of results). No model, no GPU.
#include "batch_sched.hpp"
#include "engine_api.hpp"
#include "engine_rt.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace mi;
using namespace mi::server_detail;

static int g_fail = 0;
#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

static void reset_rt() {
    EngineRuntime& rt = engine_rt();
    rt.spec_mode = 0;
    rt.max_verify_tokens = 16;
    rt.df_chain_blocks = 1;
    rt.dyn_horizon = true;
    rt.metal_runner = 0;
    rt.moe_batched = 0;
    rt.ane_prefill_enabled = true;
    rt.max_batch = 1;
    rt.has_spec_mode = rt.has_max_verify_tokens = rt.has_df_chain_blocks = rt.has_dyn_horizon = false;
    rt.has_metal_runner = rt.has_moe_batched = false;
    rt.ane_loaded = false;
}

static void test_config_validation() {
    reset_rt();
    EngineRuntime& rt = engine_rt();
    using engine_api::apply_config;

    auto r = apply_config("not json", 4);
    CHECK(r.status == 400, "invalid JSON -> 400");
    r = apply_config("[1,2]", 4);
    CHECK(r.status == 400, "array body -> 400");
    r = apply_config("{}", 4);
    CHECK(r.status == 400, "empty object -> 400");
    r = apply_config(R"({"bogus": 1})", 4);
    CHECK(r.status == 400 && r.param == "bogus", "unknown key -> 400 with param");
    r = apply_config(R"({"kv_bits": 4})", 4);
    CHECK(r.status == 409 && r.error_type == "reload_required", "load-time key -> 409 reload_required");

    // Knob not wired by this build -> 409 unsupported, nothing applied.
    r = apply_config(R"({"spec_mode": "tree24"})", 4);
    CHECK(r.status == 409 && r.error_type == "unsupported", "unwired spec_mode -> 409 unsupported");
    rt.has_spec_mode = true;
    r = apply_config(R"({"spec_mode": "tree99"})", 4);
    CHECK(r.status == 400, "bad enum -> 400");
    r = apply_config(R"({"spec_mode": 3})", 4);
    CHECK(r.status == 400, "wrong type -> 400");
    r = apply_config(R"({"spec_mode": "tree24"})", 4);
    CHECK(r.status == 200 && rt.spec_mode.load() == int(SpecMode::Tree24), "spec_mode applied");

    // max_batch: range and slot bound.
    r = apply_config(R"({"max_batch": 0})", 4);
    CHECK(r.status == 400, "max_batch 0 -> 400");
    r = apply_config(R"({"max_batch": 2.5})", 4);
    CHECK(r.status == 400, "max_batch non-integer -> 400");
    r = apply_config(R"({"max_batch": 3})", 2);
    CHECK(r.status == 409 && r.error_type == "reload_required", "max_batch above slots -> 409");
    r = apply_config(R"({"max_batch": 2})", 2);
    CHECK(r.status == 200 && rt.max_batch.load() == 2, "max_batch applied");

    // All-or-nothing: one bad key leaves the good ones unapplied.
    rt.has_max_verify_tokens = true;
    rt.max_verify_tokens = 16;
    r = apply_config(R"({"max_verify_tokens": 24, "max_batch": 9})", 4);
    CHECK(r.status == 400 && rt.max_verify_tokens.load() == 16, "mixed batch is all-or-nothing");
    r = apply_config(R"({"max_verify_tokens": 33})", 4);
    CHECK(r.status == 400, "max_verify_tokens 33 -> 400");
    r = apply_config(R"({"max_verify_tokens": 24})", 4);
    CHECK(r.status == 200 && rt.max_verify_tokens.load() == 24, "max_verify_tokens applied");

    // ANE: enabling without packs is a reload, disabling is always allowed.
    r = apply_config(R"({"ane_prefill_enabled": true})", 4);
    CHECK(r.status == 409, "enable ANE without packs -> 409");
    r = apply_config(R"({"ane_prefill_enabled": "yes"})", 4);
    CHECK(r.status == 400, "ANE non-bool -> 400");
    r = apply_config(R"({"ane_prefill_enabled": false})", 4);
    CHECK(r.status == 200 && !rt.ane_prefill_enabled.load(), "disable ANE");
    rt.ane_loaded = true;
    r = apply_config(R"({"ane_prefill_enabled": true})", 4);
    CHECK(r.status == 200 && rt.ane_active(), "enable ANE when loaded");

    rt.has_moe_batched = true;
    rt.has_metal_runner = true;
    rt.has_dyn_horizon = true;
    rt.has_df_chain_blocks = true;
    r = apply_config(R"({"moe_batched":"per-slot","metal_runner":"mtl3","dyn_horizon":false,"df_chain_blocks":2})", 4);
    CHECK(r.status == 200 && rt.moe_batched.load() == int(MoeBatched::PerSlot) &&
              rt.metal_runner.load() == int(MetalRunner::Mtl3) && !rt.dyn_horizon.load() && rt.df_chain_blocks.load() == 2,
          "multi-key apply");
    r = apply_config(R"({"df_chain_blocks":3})", 4);
    CHECK(r.status == 400, "df_chain_blocks 3 -> 400");
}

static void test_info_json() {
    reset_rt();
    ModelInfo mi;
    mi.arch = "qwen4";
    mi.model_dir = "/m";
    mi.max_seq_len = 1024;
    engine_api::InfoContext c;
    c.info = &mi;
    c.model_id = "x";
    c.seq_slots = 4;
    const Json j = engine_api::build_info(c);
    const std::string s = j.dump();
    for (const char* k : {"model_path", "model_name", "bpw", "moe_bits", "hc_bits", "kv_bits", "ane_enabled", "ane_loaded",
                          "ane_rows", "metal_runner", "moe_batched", "ple_resident", "spec_mode", "drafter",
                          "max_verify_tokens", "df_chain_blocks", "dyn_horizon", "max_batch", "loop_depth",
                          "memory_footprint_gib", "telemetry", "ttft_ms", "mutable_keys", "batch"}) {
        CHECK(j.contains(k), (std::string("info has ") + k).c_str());
    }
    CHECK(j["telemetry"]["ttft_ms"].is_null(), "no request yet -> null telemetry");
    LastRequestTelemetry t;
    t.valid = true;
    t.ttft_ms = 12.5;
    t.ane_used = true;
    engine_rt().set_last(t);
    const Json j2 = engine_api::build_info(c);
    CHECK(j2["telemetry"]["ttft_ms"].as_double() == 12.5 && j2["ttft_ms"].as_double() == 12.5, "telemetry nested and top-level");
    CHECK(j2["telemetry"]["ane_used"].as_bool(), "ane_used reported");
    // Re-parse to make sure the dump is valid JSON.
    const Json back = parse_json(j2.dump());
    CHECK(back.is_object(), "info dump is valid JSON");
}

static void test_slot_pool() {
    SlotPool pool(3);
    std::atomic<int> limit{2};
    auto lim = [&] { return limit.load(); };
    const int a = pool.acquire({1, 2, 3}, lim);
    const int b = pool.acquire({4, 5, 6}, lim);
    CHECK(a != b && a >= 0 && b >= 0, "two distinct slots");
    CHECK(pool.try_acquire({}, limit.load()) < 0, "limit 2 reached");
    pool.release(a, {1, 2, 3, 9});
    pool.release(b, {4, 5, 6, 9});
    // Prefix affinity: the slot that last served {4,5,6,...} is preferred.
    const int c = pool.acquire({4, 5, 6, 7}, lim);
    CHECK(c == b, "prefix affinity");
    // A third requester waits until limit grows or a slot frees.
    std::atomic<int> got{-1};
    const int d = pool.acquire({1, 2, 3}, lim);
    CHECK(d == a, "second affinity");
    std::thread th([&] { got = pool.acquire({}, lim); });
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    CHECK(got.load() == -1, "waits at limit");
    CHECK(pool.queued() == 1, "queued count");
    limit = 3;
    pool.wake();
    th.join();
    CHECK(got.load() >= 0 && got.load() != c && got.load() != d, "admitted after limit raised");
    // Cancellation returns -1 and does not block later tickets.
    std::atomic<bool> cancel{false};
    std::atomic<int> got2{-2};
    std::thread th2([&] { got2 = pool.acquire({}, lim, [&] { return cancel.load(); }); });
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    cancel = true;
    th2.join();
    CHECK(got2.load() == -1, "cancelled acquire");
    pool.release(c, {});
    const int e = pool.try_acquire({}, 3);
    CHECK(e == c, "slot reusable after cancel");
}

// Fake model: each slot has its own counter; a step adds the token to it and returns slot*1000 + counter.
static void test_batch_gate() {
    BatchGate gate;
    std::mutex model_mtx;
    std::vector<int> state(4, 0);
    std::atomic<int> calls{0}, max_rows{0};
    BatchGate::RunBatch run = [&](std::vector<BatchSubmission*>& subs) {
        ++calls;
        max_rows = std::max<int>(max_rows.load(), int(subs.size()));
        std::set<int> seen;
        for (auto* s : subs) {
            if (!seen.insert(s->slot).second) s->error = "duplicate slot in one batch";
            state[size_t(s->slot)] += s->token;
            s->out_token = s->slot * 1000 + state[size_t(s->slot)];
        }
    };
    constexpr int kThreads = 4, kSteps = 200;
    std::vector<std::thread> th;
    std::atomic<int> errors{0};
    for (int t = 0; t < kThreads; ++t) {
        th.emplace_back([&, t] {
            BatchGate::DecoderScope scope(gate);
            int expect = 0;
            for (int i = 0; i < kSteps; ++i) {
                BatchSubmission sub;
                sub.slot = t;
                sub.token = 1 + (i % 3);
                gate.step(sub, model_mtx, 4, std::chrono::microseconds(2000), run);
                expect += sub.token;
                if (!sub.error.empty() || sub.out_token != t * 1000 + expect) ++errors;
            }
        });
    }
    for (auto& x : th) x.join();
    CHECK(errors.load() == 0, "every request sees only its own slot's results");
    CHECK(calls.load() < kThreads * kSteps, "steps were coalesced");
    CHECK(max_rows.load() >= 2 && max_rows.load() <= 4, "batch size bounded by max_rows");
    for (int t = 0; t < kThreads; ++t) {
        int expect = 0;
        for (int i = 0; i < kSteps; ++i) expect += 1 + (i % 3);
        CHECK(state[size_t(t)] == expect, "per-slot state isolated");
    }
    // Errors thrown by the batch reach every participant.
    BatchSubmission sub;
    sub.slot = 0;
    gate.step(sub, model_mtx, 4, std::chrono::microseconds(100),
              [](std::vector<BatchSubmission*>&) { throw std::runtime_error("boom"); });
    CHECK(sub.error == "boom", "exception propagated");
}

int main() {
    test_config_validation();
    test_info_json();
    test_slot_pool();
    test_batch_gate();
    if (g_fail) {
        std::fprintf(stderr, "test_serve_batch: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_serve_batch: OK\n");
    return 0;
}
