// GET /v1/engine/info and POST /v1/engine/config: JSON build and validation over mi::engine_rt(), with no sockets so
// tests can drive them directly.
#pragma once

#include "engine_rt.hpp"
#include "json.hpp"
#include "model.hpp"
#include "vm_stats.hpp"

#include <chrono>
#include <cmath>
#include <string>
#include <vector>

namespace mi::engine_api {

struct InfoContext {
    const ModelInfo* info = nullptr;
    std::string model_id;
    std::string version;
    int seq_slots = 1;        // sequence slots allocated at load (upper bound for max_batch)
    int active = 0;           // requests holding a slot
    int queued = 0;           // requests waiting for a slot
    double uptime_s = 0.0;
};

inline Json num_or_null(double v, bool valid) { return valid && std::isfinite(v) ? Json(v) : Json(nullptr); }

inline Json::Array mutable_keys(int seq_slots) {
    const EngineRuntime& rt = engine_rt();
    Json::Array keys;
    if (rt.has_spec_mode.load()) keys.push_back(Json("spec_mode"));
    if (rt.has_max_verify_tokens.load()) keys.push_back(Json("max_verify_tokens"));
    if (rt.has_df_chain_blocks.load()) keys.push_back(Json("df_chain_blocks"));
    if (rt.has_dyn_horizon.load()) keys.push_back(Json("dyn_horizon"));
    if (rt.has_metal_runner.load()) keys.push_back(Json("metal_runner"));
    if (rt.has_moe_batched.load()) keys.push_back(Json("moe_batched"));
    if (rt.ane_loaded.load()) keys.push_back(Json("ane_prefill_enabled"));
    if (seq_slots >= 1) keys.push_back(Json("max_batch"));
    return keys;
}

inline Json build_info(const InfoContext& c) {
    const EngineRuntime& rt = engine_rt();
    Json::Object o;
    o["object"] = "engine.info";
    o["version"] = c.version;
    o["model_name"] = c.model_id;
    o["model_path"] = c.info ? c.info->model_dir : std::string();
    o["arch"] = c.info ? c.info->arch : std::string();
    o["quant_desc"] = c.info ? c.info->quant_desc : std::string();
    const double bpw = rt.bpw.load();
    o["bpw"] = num_or_null(bpw, bpw > 0.0);
    o["moe_bits"] = rt.moe_bits();
    const int hcb = rt.hc_bits.load();
    o["hc_bits"] = hcb > 0 ? Json(hcb) : Json(nullptr);
    o["kv_bits"] = rt.kv_bits.load();
    o["ane_loaded"] = rt.ane_loaded.load();
    o["ane_prefill_enabled"] = rt.ane_prefill_enabled.load();
    o["ane_enabled"] = rt.ane_active();
    const int rows = rt.ane_rows.load();
    o["ane_rows"] = rows > 0 ? Json(rows) : Json(nullptr);
    const std::string ane_dir = rt.ane_dir();
    o["ane_dir"] = ane_dir.empty() ? Json(nullptr) : Json(ane_dir);
    o["metal_runner"] = metal_runner_name(static_cast<MetalRunner>(rt.metal_runner.load()));
    o["moe_batched"] = moe_batched_name(static_cast<MoeBatched>(rt.moe_batched.load()));
    o["ple_resident"] = rt.ple_resident.load();
    o["spec_mode"] = spec_mode_name(static_cast<SpecMode>(rt.spec_mode.load()));
    o["drafter"] = rt.drafter();
    o["max_verify_tokens"] = rt.max_verify_tokens.load();
    o["df_chain_blocks"] = rt.df_chain_blocks.load();
    o["dyn_horizon"] = rt.dyn_horizon.load();
    o["max_batch"] = rt.max_batch.load();
    o["loop_depth"] = rt.loop_depth.load();
    o["max_seq"] = c.info ? c.info->max_seq_len : 0;
    o["mutable_keys"] = mutable_keys(c.seq_slots);

    Json::Object batch;
    batch["active"] = c.active;
    batch["queued"] = c.queued;
    batch["max_batch"] = rt.max_batch.load();
    batch["seq_slots"] = c.seq_slots;
    o["batch"] = std::move(batch);

    const uint64_t fp_bytes = vm::query_phys_footprint_bytes();
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double fp_gib = double(fp_bytes) / kGiB;
    o["memory_footprint_gib"] = num_or_null(fp_gib, fp_bytes > 0);
    Json::Object mem;
    mem["phys_footprint_gib"] = num_or_null(fp_gib, fp_bytes > 0);
    mem["weights_gib"] = c.info ? Json(double(c.info->mapped_weight_bytes) / kGiB) : Json(nullptr);
    mem["kv_gib"] = c.info ? Json(double(c.info->kv_cache_bytes) / kGiB) : Json(nullptr);
    const int64_t ane_b = rt.ane_bytes.load();
    mem["ane_gib"] = ane_b > 0 ? Json(double(ane_b) / kGiB) : Json(nullptr);
    mem["swap_used_gib"] = Json(double(vm::query_swap_used_bytes()) / kGiB);
    o["memory"] = std::move(mem);

    const LastRequestTelemetry t = rt.last();
    Json::Object tel;
    tel["ttft_ms"] = num_or_null(t.ttft_ms, t.valid);
    tel["prefill_tok_s"] = num_or_null(t.prefill_tok_s, t.valid);
    tel["decode_tok_s"] = num_or_null(t.decode_tok_s, t.valid);
    tel["tok_per_round"] = num_or_null(t.tok_per_round, t.valid);
    tel["draft_accept_pct"] = num_or_null(t.draft_accept_pct, t.valid && t.draft_accept_pct >= 0.0);
    tel["verify_ms"] = num_or_null(t.verify_ms, t.valid && t.verify_ms > 0.0);
    tel["ane_used"] = t.valid ? Json(t.ane_used) : Json(nullptr);
    tel["prompt_tokens"] = t.valid ? Json(t.prompt_tokens) : Json(nullptr);
    tel["cached_tokens"] = t.valid ? Json(t.cached_tokens) : Json(nullptr);
    tel["completion_tokens"] = t.valid ? Json(t.completion_tokens) : Json(nullptr);
    tel["batch_size"] = t.valid ? Json(t.batch_size) : Json(nullptr);
    tel["finished_unix_ms"] = t.valid ? Json(t.finished_unix_ms) : Json(nullptr);
    // The UI reads these either nested or at the top level.
    for (const auto& kv : tel) o[kv.first] = kv.second;
    o["telemetry"] = std::move(tel);
    o["uptime_s"] = c.uptime_s;
    return Json(std::move(o));
}

struct ConfigResult {
    int status = 200;          // 200, 400 (invalid), 409 (reload_required / unsupported)
    std::string error_type;    // "invalid_request_error" | "reload_required" | "unsupported"
    std::string param;
    std::string message;
    Json::Object applied;
};

// Validates every key of `body` first and applies nothing unless all of them are valid (all-or-nothing).
inline ConfigResult apply_config(const std::string& body, int seq_slots) {
    ConfigResult r;
    auto fail = [&](int status, const char* type, const std::string& param, std::string msg) {
        r.status = status;
        r.error_type = type;
        r.param = param;
        r.message = std::move(msg);
        r.applied.clear();
        return r;
    };
    Json j;
    try {
        j = parse_json(body, 4096);
    } catch (const std::exception& e) {
        return fail(400, "invalid_request_error", "", std::string("invalid JSON: ") + e.what());
    }
    if (!j.is_object()) return fail(400, "invalid_request_error", "", "body must be a JSON object");
    if (j.as_object().empty()) return fail(400, "invalid_request_error", "", "no settings given");

    EngineRuntime& rt = engine_rt();
    static const char* kReload[] = {"kv_bits", "moe_bits", "hc_bits", "bpw", "ane_rows", "ane_models", "ane_dir",
                                    "ple_resident", "loop_depth", "model", "model_path", "checkpoint", "drafter"};

    struct Pending { int kind; int iv; bool bv; };
    enum { kSpec, kVerify, kChain, kDyn, kRunner, kMoe, kAne, kBatch };
    std::vector<Pending> todo;

    auto want_int = [&](const std::string& k, const Json& v, int lo, int hi, int& out) -> bool {
        if (!v.is_number()) { fail(400, "invalid_request_error", k, k + " must be an integer"); return false; }
        const double d = v.as_double();
        if (!std::isfinite(d) || std::floor(d) != d || d < lo || d > hi) {
            fail(400, "invalid_request_error", k,
                 k + " must be an integer in " + std::to_string(lo) + ".." + std::to_string(hi));
            return false;
        }
        out = static_cast<int>(d);
        return true;
    };
    auto want_bool = [&](const std::string& k, const Json& v, bool& out) -> bool {
        if (!v.is_bool()) { fail(400, "invalid_request_error", k, k + " must be a boolean"); return false; }
        out = v.as_bool();
        return true;
    };
    auto want_str = [&](const std::string& k, const Json& v, std::string& out) -> bool {
        if (!v.is_string()) { fail(400, "invalid_request_error", k, k + " must be a string"); return false; }
        out = v.as_string();
        return true;
    };
    auto unsupported = [&](const std::string& k) {
        fail(409, "unsupported", k, k + " is not adjustable at runtime by this build");
    };

    for (const auto& kv : j.as_object()) {
        const std::string& k = kv.first;
        const Json& v = kv.second;
        bool is_reload = false;
        for (const char* rk : kReload) is_reload = is_reload || k == rk;
        if (is_reload) return fail(409, "reload_required", k, k + " is fixed at load time; restart the server to change it");

        if (k == "spec_mode") {
            std::string s; SpecMode m{};
            if (!want_str(k, v, s)) return r;
            if (!parse_spec_mode(s, m))
                return fail(400, "invalid_request_error", k, "spec_mode must be one of auto|tree24|tree16|chain8|copy32|mtp|m1");
            if (!rt.has_spec_mode.load()) { unsupported(k); return r; }
            todo.push_back({kSpec, static_cast<int>(m), false});
        } else if (k == "max_verify_tokens") {
            int n = 0;
            if (!want_int(k, v, 1, EngineRuntime::kMaxVerifyTokens, n)) return r;
            if (!rt.has_max_verify_tokens.load()) { unsupported(k); return r; }
            todo.push_back({kVerify, n, false});
        } else if (k == "df_chain_blocks") {
            int n = 0;
            if (!want_int(k, v, 1, 2, n)) return r;
            if (!rt.has_df_chain_blocks.load()) { unsupported(k); return r; }
            todo.push_back({kChain, n, false});
        } else if (k == "dyn_horizon") {
            bool b = false;
            if (!want_bool(k, v, b)) return r;
            if (!rt.has_dyn_horizon.load()) { unsupported(k); return r; }
            todo.push_back({kDyn, 0, b});
        } else if (k == "metal_runner") {
            std::string s; MetalRunner m{};
            if (!want_str(k, v, s)) return r;
            if (!parse_metal_runner(s, m)) return fail(400, "invalid_request_error", k, "metal_runner must be mtl4 or mtl3");
            if (!rt.has_metal_runner.load()) { unsupported(k); return r; }
            todo.push_back({kRunner, static_cast<int>(m), false});
        } else if (k == "moe_batched") {
            std::string s; MoeBatched m{};
            if (!want_str(k, v, s)) return r;
            if (!parse_moe_batched(s, m)) return fail(400, "invalid_request_error", k, "moe_batched must be grouped or per-slot");
            if (!rt.has_moe_batched.load()) { unsupported(k); return r; }
            todo.push_back({kMoe, static_cast<int>(m), false});
        } else if (k == "ane_prefill_enabled" || k == "ane_enabled") {
            bool b = false;
            if (!want_bool(k, v, b)) return r;
            if (b && !rt.ane_loaded.load())
                return fail(409, "reload_required", k, "ANE packs are not loaded; restart with --ane-models <dir>");
            todo.push_back({kAne, 0, b});
        } else if (k == "max_batch") {
            int n = 0;
            if (!want_int(k, v, 1, EngineRuntime::kMaxBatch, n)) return r;
            if (n > seq_slots)
                return fail(409, "reload_required", k,
                            "max_batch " + std::to_string(n) + " exceeds the " + std::to_string(seq_slots) +
                                " sequence slots allocated at load; restart with --max-batch " + std::to_string(n));
            todo.push_back({kBatch, n, false});
        } else {
            return fail(400, "invalid_request_error", k, "unknown setting: " + k);
        }
    }

    for (const Pending& p : todo) {
        switch (p.kind) {
            case kSpec: rt.spec_mode.store(p.iv); r.applied["spec_mode"] = spec_mode_name(static_cast<SpecMode>(p.iv)); break;
            case kVerify: rt.max_verify_tokens.store(p.iv); r.applied["max_verify_tokens"] = p.iv; break;
            case kChain: rt.df_chain_blocks.store(p.iv); r.applied["df_chain_blocks"] = p.iv; break;
            case kDyn: rt.dyn_horizon.store(p.bv); r.applied["dyn_horizon"] = p.bv; break;
            case kRunner:
                rt.metal_runner.store(p.iv);
                r.applied["metal_runner"] = metal_runner_name(static_cast<MetalRunner>(p.iv));
                break;
            case kMoe:
                rt.moe_batched.store(p.iv);
                r.applied["moe_batched"] = moe_batched_name(static_cast<MoeBatched>(p.iv));
                break;
            case kAne: rt.ane_prefill_enabled.store(p.bv); r.applied["ane_prefill_enabled"] = p.bv; break;
            case kBatch: rt.max_batch.store(p.iv); r.applied["max_batch"] = p.iv; break;
        }
    }
    return r;
}

inline Json error_json(const ConfigResult& r) {
    Json::Object e;
    e["message"] = r.message;
    e["type"] = r.error_type;
    e["param"] = r.param.empty() ? Json(nullptr) : Json(r.param);
    Json::Object o;
    o["error"] = std::move(e);
    return Json(std::move(o));
}

}  // namespace mi::engine_api
