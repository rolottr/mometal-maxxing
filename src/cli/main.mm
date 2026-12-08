#import <Foundation/Foundation.h>

#include "ane_builder.hpp"
#include "ane_policy.hpp"
#include "ane_runtime.hpp"
#include "inkling2.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "model_spec.hpp"
#include "output_fsm.hpp"
#include "prefix_cache.hpp"
#include "qwen38.hpp"
#include "qwen4.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"
#include "server.hpp"
#include "tokenizer.hpp"
#include "version.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <malloc/malloc.h>
#include <memory>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace mi;
#include "cli_args.hpp"

using namespace mi;

static std::unique_ptr<Model> load_model(
    MetalContext& ctx, const std::string& dir, int max_seq, bool max_seq_explicit, bool exact_nvfp4_act,
    const std::string& mtp_dir, int mtp_depth, bool enable_pld,
    const std::string& ane_models_dir, const std::string& ane_tag, int kv_bits, bool kv_bits_explicit,
    int ane_share_layers, bool ane_share_explicit, int sparse_kv_budget = 0,
    const std::string& dflash_dir = "", bool dflash_explicit = false, int ane_rows = 256,
    bool ane_conv4d = true, bool ane_rows_explicit = false,
    const q4m::LoopOptions& loop_opt = {},
    const q4m::EditOptions& edit_opt = {}
) {
    Json cfg = parse_json(read_file_to_string(dir + "/config.json"));
    std::string mtype = cfg["model_type"].as_string();
    if (mtype == "qwen3_5" || mtype == "qwen3_5_text") {
        int q_depth = (mtp_depth > 0) ? mtp_depth : 5;
        return std::make_unique<Qwen38Model>(ctx, dir, max_seq, mtp_dir, q_depth, enable_pld, ane_models_dir, ane_tag,
                                             kv_bits, ane_share_layers, sparse_kv_budget, dflash_dir, ane_rows,
                                             ane_conv4d, ane_share_explicit);
    }
    if (mtype == "qwen4_moe" || mtype == "qwen4_moe_text") {
        // Qwen4-35B-A3B supports paged KV16/KV8/KV4 (default KV8) and speculative decoding with DFlash 2 (--dflash) or
        // its MTP head (--mtp). Report options given for other models and go on without them.
        std::vector<std::string> ignored;
        if (sparse_kv_budget > 0) ignored.push_back("--sparse-kv-budget");
        if (!ignored.empty()) {
            std::fprintf(stderr, "[mometal] Warning: Qwen4 does not support these options and ignores them:");
            for (const auto& f : ignored) std::fprintf(stderr, " %s", f.c_str());
            std::fprintf(stderr, " (native QSA sparse attention)\n");
        }
        const int q4_kv_bits = kv_bits_explicit ? kv_bits : 8;
        // ANE prefill: the input projections run as CoreML packs, a separate copy of those weights (FP16 by default, --ane-tag
        // i8 for int8 per output row), built into the cache directory on first use. Qwen4 has no single-copy ANE-share mode:
        // --ane-share and --no-ane-share both select this path. --ane-models off (or none) keeps the GPU-only prefill;
        // --ane-models <dir> uses the packs in <dir> as they are. With --ane-models auto (the default) it is on when the
        // weights, the packs and a 4 GB reserve fit in 85% of the RAM.
        Qwen4AneConfig acfg;
        const bool models_off = (ane_models_dir == "off" || ane_models_dir == "none");
        if (ane_share_explicit && ane_share_layers > 0)
            std::fprintf(stderr, "[mometal] Note: Qwen4 has no single-copy --ane-share; it uses the separate-copy CoreML path "
                                 "(its own copy of the input projections, works with SIP on)%s\n",
                         models_off ? ", which --ane-models off turns off" : "");
        if (!models_off) {
            const int q4_ane_rows = ane_rows_explicit ? ane_rows : 256;
            AneLinearBuildOptions lo;
            lo.model_dir = dir;
            lo.format = (ane_tag == "auto" || ane_tag.empty()) ? "f16" : ane_tag;
            lo.rows = q4_ane_rows;
            lo.packs = qwen4_ane_linear_packs(dir);
            const bool auto_dir = (ane_models_dir == "auto");
            bool want = !auto_dir || ane_share_explicit;
            if (!want) {
                uint64_t weights = qwen4_wired_weight_bytes(dir), ram = 0;
                size_t len = sizeof(ram);
                if (sysctlbyname("hw.memsize", &ram, &len, nullptr, 0) != 0) ram = 0;
                if (weights == 0) {
                    std::error_code ec;
                    for (const auto& f : std::filesystem::directory_iterator(dir, ec)) {
                        if (ec) break;
                        std::error_code fec;
                        if (f.path().extension() == ".safetensors" && f.is_regular_file(fec) && !fec) {
                            const auto sz = f.file_size(fec);
                            if (!fec) weights += sz;
                        }
                    }
                }
                const uint64_t packs = qwen4_ane_linear_pack_bytes(dir, lo.format);
                want = ram > 0 && weights + packs + (4ull << 30) <= ram / 100 * 85;
                if (!want)
                    std::fprintf(stderr, "[mometal] Qwen4 prefill on the GPU only: wired weights (%.1f GB) and ANE packs (%.1f GB) "
                                         "leave too little of %.0f GB RAM (pass --no-ane-share to use the ANE anyway)\n",
                                 weights / 1e9, packs / 1e9, ram / 1e9);
            }
            if (want) {
                const std::string pdir = auto_dir ? default_ane_linear_dir(dir, lo.format, q4_ane_rows) : ane_models_dir;
                std::string why;
                bool ok = verify_ane_linear_packs(lo, pdir, &why);
                if (!ok && auto_dir) {
                    lo.out_dir = pdir;
                    const AneBuildResult br = build_ane_linear_packs(lo);
                    ok = br.ok;
                    if (!ok) why = br.error;
                }
                if (ok) {
                    acfg.dir = pdir;
                    acfg.format = lo.format;
                    acfg.verified = true;
                } else {
                    std::fprintf(stderr, "[mometal] Warning: Qwen4 ANE packs in %s are not usable (%s); prefill runs on the GPU only\n",
                                 pdir.c_str(), why.c_str());
                }
            }
        }
        // Without --max-seq, Qwen4 takes its own default limit (its paged KV slabs grow lazily with the context).
        return std::make_unique<Qwen4Model>(ctx, dir, max_seq_explicit ? max_seq : Qwen4Model::kDefaultMaxContext, acfg, mtp_dir,
                                            mtp_depth, enable_pld, q4_kv_bits, dflash_dir, loop_opt, edit_opt);
    }
    if (mtype == "inkling2_loop" || mtype == "inkling2_loop_text") {
        std::vector<std::string> ignored;
        if (kv_bits_explicit && kv_bits != 16) ignored.push_back("--kv-bits");
        if (dflash_explicit && !dflash_dir.empty() && dflash_dir != "off" && dflash_dir != "none") ignored.push_back("--dflash");
        if (ane_share_explicit && ane_share_layers > 0) ignored.push_back("--ane-share");
        if (ane_models_dir != "auto" && ane_models_dir != "off" && ane_models_dir != "none") ignored.push_back("--ane-models");
        if (sparse_kv_budget > 0) ignored.push_back("--sparse-kv-budget");
        if (!ignored.empty()) {
            std::fprintf(stderr, "[mometal] Warning: Inkling2 ignores Qwen-only options:");
            for (const auto& f : ignored) std::fprintf(stderr, " %s", f.c_str());
            std::fprintf(stderr, "\n");
        }
        int i_depth = (mtp_depth > 0) ? mtp_depth : 3;
        return std::make_unique<Inkling2Model>(ctx, dir, max_seq, exact_nvfp4_act, mtp_dir, i_depth);
    }
    throw std::runtime_error("Unsupported model_type in config.json: " + mtype);
}


// The command line: runtime model/tokenizer state and command entry points.
struct Cli : CliOptions {
    // The tokenizer loads on a second thread while the model initializes. The guard joins the thread before
    // tok is destroyed; the model and the Metal context are destroyed first.
    Tokenizer tok;
    std::thread tok_thread;
    std::exception_ptr tok_err;
    double tok_load_ms = 0.0;
    bool tok_started = false;
    struct TokJoinGuard {
        std::thread& t;
        ~TokJoinGuard() { if (t.joinable()) t.join(); }
    } tok_join_guard{tok_thread};
    std::unique_ptr<MetalContext> ctx_ptr;
    std::unique_ptr<Model> model;

    int build_ane();
    void prepare_ane_models();
    int run_command();
    void wait_for_tokenizer();
    void index_suffix_dirs();

    int verify();
    int eval_ppl();
    int bench();
    int serve();
    int run();
    int chat();
};


#include "cli_eval.hpp"

// mometal build-ane: builds the CoreML MLP packs for the Neural Engine. Loads no model.
int Cli::build_ane() {
    try {
        @autoreleasepool {
            // Qwen4: the input projection packs (FP16 by default, i8 for int8 per output row).
            if (std::vector<AneLinearPack> lp = qwen4_ane_linear_packs(model_dir); !lp.empty()) {
                AneLinearBuildOptions lo;
                lo.model_dir = model_dir;
                lo.out_dir = ane_out_dir;
                lo.format = (ane_format == "auto" || ane_format.empty()) ? "f16" : ane_format;
                lo.rows = ane_rows_explicit ? ane_rows : 256;
                lo.workers = ane_workers;
                lo.packs = std::move(lp);
                AneBuildResult r = build_ane_linear_packs(lo);
                if (!r.ok) {
                    std::fprintf(stderr, "Error: %s\n", r.error.c_str());
                    return 1;
                }
                return 0;
            }
            AneBuildOptions bopt;
            bopt.model_dir = model_dir;
            bopt.out_dir = ane_out_dir;
            bopt.format = ane_format;
            bopt.tag = ane_tag;
            bopt.layers_spec = ane_layers_spec;
            bopt.alpha = ane_alpha;
            bopt.mse_clip = ane_mse_clip;
            bopt.rows = ane_rows;
            bopt.conv4d = ane_conv4d;
            bopt.workers = ane_workers;
            AneBuildResult r = build_ane_mlps_native(bopt);
            if (!r.ok) {
                std::fprintf(stderr, "Error: %s\n", r.error.c_str());
                return 1;
            }
            return 0;
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal: %s\n", ex.what());
        return 1;
    }
}

void Cli::prepare_ane_models() {
    // Optional --ane-conv4d auto-build. It runs after subcommand validation, so an invalid command builds
    // nothing, and inside an @autoreleasepool, so the build's Obj-C objects are released when it ends.
    @autoreleasepool {
        auto is_dir_safe = [](const std::string& p) {
            std::error_code ec;
            return std::filesystem::is_directory(p, ec) && !ec;
        };
        // When --ane-models <dir> is given with --ane-tag auto, use the tag of an already-built
        // L0_mlp_p0_<tag>.mlmodelc pack in <dir> (nf4, then lut4, then hf4, then any other tag).
        if (!ane_models_dir.empty() && ane_models_dir != "auto" &&
            ane_models_dir != "off" && ane_models_dir != "none" &&
            (ane_tag == "auto" || ane_tag.empty()) && is_dir_safe(ane_models_dir)) {
            auto has_p0 = [&](const std::string& t) {
                return is_dir_safe(ane_models_dir + "/L0_mlp_p0_" + t + ".mlmodelc");
            };
            auto has_p1 = [&](const std::string& t) {
                return is_dir_safe(ane_models_dir + "/L0_mlp_p1_" + t + ".mlmodelc");
            };
            std::string detected_tag;
            const auto preferred_tags = mi::preferred_ane_format_order(mi::detect_ane_arch());
            for (const char* t : preferred_tags) {
                if (has_p0(t) && has_p1(t)) { detected_tag = t; break; }
            }
            if (detected_tag.empty()) {
                for (const char* t : preferred_tags) {
                    if (has_p0(t)) { detected_tag = t; break; }
                }
            }
            if (detected_tag.empty()) {
                std::vector<std::string> found_tags;
                std::error_code ec;
                const std::string pfx = "L0_mlp_p0_";
                const std::string sfx = ".mlmodelc";
                for (const auto& entry : std::filesystem::directory_iterator(ane_models_dir, ec)) {
                    if (ec) break;
                    std::error_code dec;
                    if (!entry.is_directory(dec) || dec) continue;
                    std::string fn = entry.path().filename().string();
                    if (fn.size() > pfx.size() + sfx.size() &&
                        fn.compare(0, pfx.size(), pfx) == 0 &&
                        fn.compare(fn.size() - sfx.size(), sfx.size(), sfx) == 0) {
                        found_tags.push_back(fn.substr(pfx.size(), fn.size() - pfx.size() - sfx.size()));
                    }
                }
                std::sort(found_tags.begin(), found_tags.end());
                for (const auto& t : found_tags) {
                    if (has_p1(t)) { detected_tag = t; break; }
                }
                if (detected_tag.empty() && !found_tags.empty()) {
                    detected_tag = found_tags.front();
                }
            }
            if (!detected_tag.empty()) {
                ane_tag = detected_tag;
            }
        }
        bool is_qwen_model = false;
        try {
            Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
            std::string mtype = cfg["model_type"].as_string();
            is_qwen_model = (mtype == "qwen3_5" || mtype == "qwen3_5_text");
        } catch (...) {}

        if (is_qwen_model && ane_conv4d_explicit && ane_conv4d && ane_models_dir == "auto") {
            std::string want_fmt = resolve_ane_build_format((ane_tag == "auto" || ane_tag.empty()) ? "auto" : ane_tag);
            std::string want_tag = (ane_tag == "auto" || ane_tag.empty()) ? want_fmt : ane_tag;
            std::string c4d_dir = default_ane_cache_dir(model_dir, want_fmt, ane_rows, /*conv4d=*/true);
            if (!verify_ane_pack_matches_model(model_dir, c4d_dir, want_tag, /*require_meta=*/true, ane_rows, 1)) {
                AneBuildOptions bopt;
                bopt.model_dir = model_dir;
                bopt.out_dir = c4d_dir;
                bopt.format = want_fmt;
                bopt.tag = want_tag;
                bopt.rows = ane_rows;
                bopt.conv4d = true;
                bopt.workers = ane_workers;
                bopt.alpha = ane_alpha;
                bopt.mse_clip = ane_mse_clip;
                AneBuildResult br = build_ane_mlps_native(bopt);
                if (br.ok) {
                    ane_models_dir = br.out_dir;
                } else {
                    std::fprintf(stderr, "[mometal] Warning: ANE conv4d auto-build failed: %s (continuing with fallback)\n",
                                 br.error.c_str());
                }
            } else {
                ane_models_dir = c4d_dir;
            }
        }
    }
}

// Loads the model, and the tokenizer for the commands that need one, then runs the command.
int Cli::run_command() {
    prepare_ane_models();

    const bool need_tokenizer = (cmd == "serve" || cmd == "run" || cmd == "chat" ||
                                 (cmd == "bench" && !bench_synthetic));

    // Load the tokenizer on a second thread while the model initializes.
    if (need_tokenizer) {
        std::string pre_arch;
        try {
            Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
            std::string mtype = cfg["model_type"].as_string();
            if (mtype == "qwen3_5" || mtype == "qwen3_5_text") pre_arch = "qwen38";
            else if (mtype == "qwen4_moe" || mtype == "qwen4_moe_text") pre_arch = "qwen4";
            else if (mtype == "inkling2_loop" || mtype == "inkling2_loop_text") pre_arch = "inkling2";
        } catch (...) {}
        if (!pre_arch.empty()) {
            tok_started = true;
            tok_thread = std::thread([this, model_dir = model_dir, pre_arch]() {
                @autoreleasepool {
                    try {
                        auto t0 = std::chrono::steady_clock::now();
                        tok.load(model_dir, pre_arch);
                        tok_load_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                    } catch (...) {
                        tok_err = std::current_exception();
                    }
                }
            });
        }
    }

    // Model initialization has its own @autoreleasepool, so its temporary Obj-C objects are freed before serving.
    @autoreleasepool {
        ctx_ptr = std::make_unique<MetalContext>();
        model = load_model(*ctx_ptr, model_dir, max_seq, max_seq_explicit, exact_nvfp4_act, mtp_dir, mtp_depth, enable_pld,
                           ane_models_dir, ane_tag, kv_bits, kv_bits_explicit, ane_share_layers, ane_share_explicit,
                           sparse_kv_budget, dflash_dir, dflash_explicit, ane_rows, ane_conv4d, ane_rows_explicit,
                           loop_opt, edit_opt);
    }
    malloc_zone_pressure_relief(nullptr, 0);
    MetalContext& ctx = *ctx_ptr;
    const ModelInfo& info = model->info();

    std::fprintf(stderr,
        "[mometal] GPU: %s (Apple%d | ~%d cores | ~%.0f GB/s | max working set %.1f GB)\n"
        "[mometal] Model: %s | %s | layers=%d visits=%d | weights=%.2f GB (mmap) | cache=%.2f GB | load=%.1f ms\n",
        ctx.device_name().c_str(),
        static_cast<int>(ctx.gpu_tier()),
        ctx.estimated_gpu_cores(),
        ctx.estimated_bandwidth_gbs(),
        ctx.recommended_max_working_set_size() / (1024.0 * 1024.0 * 1024.0),
        info.arch.c_str(), info.quant_desc.c_str(),
        info.num_layers, info.num_visits,
        info.mapped_weight_bytes / (1024.0 * 1024.0 * 1024.0),
        info.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0),
        info.load_time_ms);

    if (cmd == "verify") return verify();
    if (cmd == "eval-ppl") return eval_ppl();
    if (cmd == "bench") return bench();

    // The remaining commands need the tokenizer.
    @autoreleasepool {
        wait_for_tokenizer();
        if (!suffix_dirs.empty()) index_suffix_dirs();
    }
    malloc_zone_pressure_relief(nullptr, 0);

    if (cmd == "serve") return serve();
    if (cmd == "run") return run();
    if (cmd == "chat") return chat();

    std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    print_usage();
    return 1;
}

// Joins the tokenizer thread, or loads the tokenizer here when no thread was started.
void Cli::wait_for_tokenizer() {
    const ModelInfo& info = model->info();
    auto tok_t0 = std::chrono::steady_clock::now();
    if (tok_thread.joinable()) tok_thread.join();
    if (tok_err) std::rethrow_exception(tok_err);
    if (!tok_started) {
        tok.load(model_dir, info.arch);
        tok_load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tok_t0).count();
    }
    double wait_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tok_t0).count();
    std::fprintf(stderr, "[mometal] Tokenizer loaded (%d tokens) in %.1f ms%s\n",
                 tok.vocab_size(), tok_started ? wait_ms : tok_load_ms,
                 tok_started ? " (overlapped)" : "");
}

// --suffix-dir: tokenizes the source and text files under each directory into the suffix cache, up to 2M tokens.
void Cli::index_suffix_dirs() {
        auto st0 = std::chrono::steady_clock::now();
        constexpr size_t kMaxSuffixTokens = 2000000u;
        size_t n_files = 0, n_toks = 0;
        auto is_code_ext = [](std::string ext) -> bool {
            for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            static const char* exts[] = {
                ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh", ".mm", ".m", ".metal",
                ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".sh", ".zsh",
                ".md", ".json", ".toml", ".yaml", ".yml", ".cmake", ".txt", ".swift", ".zig"
            };
            for (const char* e : exts) if (ext == e) return true;
            return false;
        };
        auto is_noisy_file = [](const std::string& fname) -> bool {
            if (fname == "package-lock.json" || fname == "yarn.lock" || fname == "pnpm-lock.yaml") return true;
            if (fname.size() > 7 && fname.compare(fname.size() - 7, 7, ".min.js") == 0) return true;
            if (fname.size() > 8 && fname.compare(fname.size() - 8, 8, ".min.css") == 0) return true;
            return false;
        };
        auto looks_binary = [](const std::string& s) -> bool {
            const size_t probe = std::min<size_t>(s.size(), 4096u);
            if (probe == 0) return true;
            size_t ctrl = 0;
            for (size_t k = 0; k < probe; ++k) {
                const unsigned char c = static_cast<unsigned char>(s[k]);
                if (c == 0u) return true; // a NUL byte means binary or UTF-16
                if (c < 0x20u && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') {
                    ++ctrl;
                }
            }
            return (ctrl * 20u > probe); // more than 5% control bytes
        };
        namespace fs = std::filesystem;
        for (const auto& dir : suffix_dirs) {
            if (n_toks >= kMaxSuffixTokens) break;
            std::error_code ec;
            struct stat dir_st{};
            if (::stat(dir.c_str(), &dir_st) != 0 || !S_ISDIR(dir_st.st_mode)) continue;
            for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
                 it != fs::recursive_directory_iterator(); it.increment(ec)) {
                if (ec) { ec.clear(); continue; }
                if (n_toks >= kMaxSuffixTokens) break;
                const auto& p = it->path();
                std::string pstr = p.string();
                struct stat lst{};
                if (::lstat(pstr.c_str(), &lst) != 0) continue;
                // Skip every symlink, whether it points to a directory or a file.
                if (S_ISLNK(lst.st_mode)) {
                    it.disable_recursion_pending();
                    continue;
                }
                std::string fname = p.filename().string();
                if (S_ISDIR(lst.st_mode)) {
                    if (fname == ".git" || fname == "build" || fname == "node_modules" ||
                        fname == ".venv" || fname == "__pycache__" || fname == "target" ||
                        fname == "dist" || fname == ".next" || fname == "vendor" ||
                        fname == "third_party" || fname == "Pods" || fname == "DerivedData") {
                        it.disable_recursion_pending();
                    }
                    continue;
                }
                if (!S_ISREG(lst.st_mode)) continue;
                if (lst.st_size <= 0 || static_cast<uint64_t>(lst.st_size) > 262144u) continue;
                if (is_noisy_file(fname)) continue;
                if (!is_code_ext(p.extension().string()) && fname != "CMakeLists.txt" && fname != "Makefile") continue;
                std::ifstream ifs(p, std::ios::binary);
                if (!ifs) continue;
                const size_t fsz = static_cast<size_t>(lst.st_size);
                std::string content(fsz, '\0');
                ifs.read(content.data(), static_cast<std::streamsize>(fsz));
                const std::streamsize got = ifs.gcount();
                if (got <= 0) continue;
                content.resize(static_cast<size_t>(got));
                if (looks_binary(content)) continue;
                auto ids = tok.encode(content, false);
                if (ids.size() >= 4) {
                    const size_t cap_rem = (kMaxSuffixTokens > n_toks) ? (kMaxSuffixTokens - n_toks) : 0u;
                    if (cap_rem < 4u) break;
                    const size_t take = std::min(ids.size(), cap_rem);
                    model->add_suffix_corpus(ids.data(), static_cast<int>(take));
                    ++n_files;
                    n_toks += take;
                    if (n_toks >= kMaxSuffixTokens) break;
                }
            }
            if (n_toks >= kMaxSuffixTokens) break;
        }
        double s_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
        std::fprintf(stderr, "[mometal] Indexed suffix corpus: %zu files, %zu tokens in %.1f ms\n",
                     n_files, n_toks, s_ms);
}


// mometal serve: the HTTP server.
int Cli::serve() {
    ServerConfig srv_cfg;
    srv_cfg.host = host;
    srv_cfg.port = port;
    srv_cfg.model_id = model_name.empty() ? default_model_id(model_dir) : model_name;
    srv_cfg.cache_dir = cache_dir;
    srv_cfg.cache_max_bytes = cache_max_bytes;
    srv_cfg.min_disk_cache_tokens = min_disk_cache_tokens;
    srv_cfg.enable_keep_warm = enable_keep_warm;
    srv_cfg.cors_origin = cors_origin;
    srv_cfg.api_key = api_key;
    srv_cfg.default_effort = effort;
    run_http_server(*model, tok, srv_cfg);
    return 0;
}

// mometal run: one prompt, generated text on stdout.
int Cli::run() {
    const ModelInfo& info = model->info();
    @autoreleasepool {
        std::vector<int> ids;
        if (!raw_prompt) {
            std::vector<ChatMessage> msgs;
            if (!system_prompt.empty()) msgs.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
            msgs.push_back(ChatMessage{"user", prompt, {}, {}, {}, {}, {}});
            ids = tok.encode_chat_template(msgs, true, effort);
        } else {
            ids = tok.encode(prompt, true);
        }
        if (ids.empty()) {
            std::fprintf(stderr, "Empty prompt after tokenization.\n");
            return 1;
        }
        if (ids.size() > static_cast<size_t>(info.max_seq_len)) {
            std::fprintf(stderr, "Error: prompt length %zu exceeds --max-seq %d.\n",
                         ids.size(), info.max_seq_len);
            return 1;
        }

        PrefixCacheManager disk_cache(cache_dir, cache_max_bytes);
        int start_idx = 0;
        double restore_ms = 0.0;
        if (disk_cache.enabled()) {
            auto tr0 = std::chrono::steady_clock::now();
            std::vector<int> restored;
            start_idx = disk_cache.try_restore(*model, ids, restored);
            auto tr1 = std::chrono::steady_clock::now();
            if (start_idx > 0) restore_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
        }

        Sampler sampler(sc);
        for (int id : ids) sampler.observe(id);

        StepStats pf{};
        int argmax_tok = 0;
        const float* logits = nullptr;
        const size_t min_save_toks = std::max<size_t>(32u, static_cast<size_t>(min_disk_cache_tokens));
        if (disk_cache.enabled() && ids.size() >= min_save_toks && start_idx < static_cast<int>(ids.size()) - 1) {
            int save_len = static_cast<int>(ids.size()) - 1;
            model->forward(ids.data() + start_idx, save_len - start_idx, nullptr, &pf);
            std::vector<int> prefix_toks(ids.begin(), ids.begin() + save_len);
            disk_cache.save(*model, prefix_toks);
            StepStats tail{};
            logits = model->forward(ids.data() + save_len, 1, sampler.is_greedy() ? &argmax_tok : nullptr, &tail);
            pf.gpu_ms += tail.gpu_ms;
        } else {
            logits = model->forward(
                ids.data() + start_idx, static_cast<int>(ids.size()) - start_idx,
                sampler.is_greedy() ? &argmax_tok : nullptr, &pf
            );
        }
        int next_tok = sampler.is_greedy() ? argmax_tok : sampler.sample(logits, info.vocab_size);

        int generated = 0;
        int mtp_acc = 0, mtp_dft = 0, mtp_rounds = 0, pld_hits = 0;
        auto t_dec0 = std::chrono::steady_clock::now();

        mi::text::OutputFsmConfig run_fsm_cfg{};
        run_fsm_cfg.parse_think_tags = false;
        run_fsm_cfg.parse_think_open = false;
        run_fsm_cfg.parse_tool_calls = false;
        run_fsm_cfg.validate_utf8 = true;
        mi::text::OutputFsm run_fsm(std::move(run_fsm_cfg));
        std::vector<mi::text::OutputEvent> run_evs;
        run_evs.reserve(4);
        auto flush_run_evs = [&]() {
            for (const auto& ev : run_evs) {
                if (!ev.text.empty()) {
                    std::fwrite(ev.text.data(), 1, ev.text.size(), stdout);
                }
            }
            if (!run_evs.empty()) std::fflush(stdout);
            run_evs.clear();
        };

        auto emit_tok = [&](int t) -> bool {
            if (is_eos_token(t, info.eos_token_ids)) return false;
            std::string piece = tok.decode_token(t, true);
            run_fsm.feed(piece, run_evs);
            flush_run_evs();
            ++generated;
            return generated < max_tokens;
        };

        bool keep = (max_tokens > 0) ? emit_tok(next_tok) : false;
        std::vector<int> batch;
        while (keep) {
            if (model->position() >= info.max_seq_len) break;
            sampler.observe(next_tok);
            const int rem_toks = max_tokens - generated;
            const bool allow_spec = (rem_toks >= 2);
            if (allow_spec && sampler.is_greedy() && model->has_mtp()) {
                model->set_max_spec_tokens(rem_toks);
                batch.clear();
                StepStats ms{};
                model->forward_mtp_greedy(next_tok, batch, &ms);
                mtp_acc += ms.mtp_accepted;
                mtp_dft += ms.mtp_drafted;
                pld_hits += ms.pld_hits;
                ++mtp_rounds;
                for (size_t j = 0; j < batch.size(); ++j) {
                    if (j + 1 < batch.size()) sampler.observe(batch[j]);
                    keep = emit_tok(batch[j]);
                    if (!keep) break;
                }
                if (batch.empty()) break;
                next_tok = batch.back();
            } else if (allow_spec && !sampler.is_greedy() && model->supports_mtp_sampled()) {
                model->set_max_spec_tokens(rem_toks);
                batch.clear();
                StepStats ms{};
                model->forward_mtp_sampled(next_tok, sampler, batch, &ms);
                mtp_acc += ms.mtp_accepted;
                mtp_dft += ms.mtp_drafted;
                pld_hits += ms.pld_hits;
                ++mtp_rounds;
                for (size_t j = 0; j < batch.size(); ++j) {
                    keep = emit_tok(batch[j]);
                    if (!keep) break;
                }
                if (batch.empty()) break;
                next_tok = batch.back();
            } else if (sampler.is_greedy()) {
                next_tok = model->forward_greedy(next_tok);
                keep = emit_tok(next_tok);
            } else {
                const float* lg = model->forward(&next_tok, 1);
                next_tok = sampler.sample(lg, info.vocab_size);
                keep = emit_tok(next_tok);
            }
        }
        model->set_max_spec_tokens(0);
        run_fsm.flush(run_evs);
        flush_run_evs();
        auto t_dec1 = std::chrono::steady_clock::now();
        double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        std::printf("\n");
        std::fprintf(stderr,
            "\n[stats] prefill: %zu tok (cached=%d, rest=%.1fms) in %.1f ms (%.1f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s)",
            ids.size(), start_idx, restore_ms, pf.gpu_ms,
            (pf.gpu_ms > 0.0) ? ((ids.size() - start_idx) / (pf.gpu_ms / 1000.0)) : 0.0,
            generated, dec_s * 1000.0, (generated > 1 && dec_s > 0.0) ? ((generated - 1) / dec_s) : 0.0);
        if (mtp_dft > 0) {
            std::fprintf(stderr, " | spec: %d/%d (%.1f%%, %.2f tok/rnd, pld=%d)",
                         mtp_acc, mtp_dft, 100.0 * mtp_acc / mtp_dft,
                         static_cast<double>(generated - 1) / std::max(1, mtp_rounds), pld_hits);
        }
        std::fprintf(stderr, "\n");
        return 0;
    }
}

// mometal chat: interactive conversation on stdin and stdout.
int Cli::chat() {
    const ModelInfo& info = model->info();
    std::vector<ChatMessage> history;
    if (!system_prompt.empty()) history.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
    std::vector<int> cached_ids;
    size_t sampler_observed_len = 0;
    PrefixCacheManager disk_cache(cache_dir, cache_max_bytes);
    Sampler sampler(sc);
    const bool is_inkling = (info.arch == "inkling2");
    auto is_thinking_effort = [](const std::string& eff) {
        std::string lo = eff;
        for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return !(lo.empty() || lo == "none" || lo == "off");
    };
    const bool thinking_enabled = is_thinking_effort(effort);

    std::fprintf(stderr, "Interactive chat started. Type /reset to clear context, /quit to exit.\n");
    std::string line;
    while (true) {
        std::fprintf(stderr, "\n> ");
        if (!std::getline(std::cin, line)) break;
        if (line == "/quit" || line == "/exit") break;
        if (line == "/reset") {
            history.clear();
            if (!system_prompt.empty()) history.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
            cached_ids.clear();
            sampler_observed_len = 0;
            model->reset();
            model->clear_ram_snapshots();
            sampler.reset(sc.seed);
            std::fprintf(stderr, "[context cleared]\n");
            continue;
        }
        if (line.empty()) continue;

        @autoreleasepool {
            history.push_back(ChatMessage{"user", line, {}, {}, {}, {}, {}});
            std::vector<int> ids = tok.encode_chat_template(history, true, effort);
            if (ids.size() > static_cast<size_t>(info.max_seq_len)) {
                history.pop_back();
                std::fprintf(stderr, "[error: prompt length %zu exceeds --max-seq %d; type /reset to clear context]\n",
                             ids.size(), info.max_seq_len);
                continue;
            }

            int start_idx = 0;
            if (!cached_ids.empty() &&
                cached_ids.size() == static_cast<size_t>(model->position()) &&
                ids.size() > cached_ids.size() &&
                std::equal(cached_ids.begin(), cached_ids.end(), ids.begin())) {
                start_idx = static_cast<int>(cached_ids.size());
            } else {
                // Try a RAM snapshot first, then a reset followed by the disk cache.
                bool ram_hit = false;
                if (ids.size() >= 2) {
                    std::vector<int> restored;
                    int n_ram = model->restore_best_ram_snapshot(ids, restored);
                    if (n_ram > 0 && static_cast<size_t>(n_ram) < ids.size() &&
                        restored.size() == static_cast<size_t>(n_ram) &&
                        n_ram == model->position()) {
                        cached_ids = std::move(restored);
                        start_idx = n_ram;
                        ram_hit = true;
                        if (disk_cache.enabled()) {
                            disk_cache.touch_prefix(*model, cached_ids);
                        }
                    }
                }
                if (!ram_hit) {
                    model->reset();
                    cached_ids.clear();
                    if (disk_cache.enabled()) {
                        std::vector<int> restored;
                        int n_rest = disk_cache.try_restore(*model, ids, restored);
                        if (n_rest > 0 && static_cast<size_t>(n_rest) < ids.size() &&
                            restored.size() == static_cast<size_t>(n_rest) &&
                            n_rest == model->position()) {
                            cached_ids = std::move(restored);
                            start_idx = n_rest;
                        } else if (n_rest > 0 || model->position() != 0) {
                            model->reset();
                        }
                    }
                }
            }

            // The sampler observes the prompt tokens, so --presence-penalty behaves as in run and serve.
            if (static_cast<size_t>(start_idx) < sampler_observed_len) {
                sampler.reset(sc.seed);
                sampler_observed_len = 0;
            }
            for (size_t k = sampler_observed_len; k < ids.size(); ++k) {
                sampler.observe(ids[k]);
            }
            sampler_observed_len = ids.size();

            StepStats pf{};
            int argmax_tok = 0;
            const float* logits = model->forward(
                ids.data() + start_idx, static_cast<int>(ids.size()) - start_idx,
                sampler.is_greedy() ? &argmax_tok : nullptr, &pf
            );
            cached_ids = ids;
            if (cached_ids.size() >= 32 && static_cast<int>(cached_ids.size()) == model->position()) {
                model->save_ram_snapshot(cached_ids, {}, /*pin_priority=*/1);
            }
            const int remaining_ctx = std::max(0, info.max_seq_len - model->position());
            const int eff_max_tokens = std::min(max_tokens, remaining_ctx);
            int next_tok = (eff_max_tokens > 0)
                ? (sampler.is_greedy() ? argmax_tok : sampler.sample(logits, info.vocab_size))
                : 0;

            mi::text::OutputFsmConfig chat_fsm_cfg{};
            chat_fsm_cfg.start_in_reasoning = thinking_enabled;
            chat_fsm_cfg.parse_think_tags = !is_inkling;
            chat_fsm_cfg.parse_think_open = !is_inkling;
            chat_fsm_cfg.parse_tool_calls = false;
            chat_fsm_cfg.strip_post_think_newlines = !is_inkling;
            chat_fsm_cfg.validate_utf8 = true;
            mi::text::OutputFsm chat_fsm(std::move(chat_fsm_cfg));
            std::vector<mi::text::OutputEvent> chat_evs;
            chat_evs.reserve(4);
            std::string clean_reasoning;
            std::string clean_content;
            int gen = 0;
            int mtp_acc = 0, mtp_dft = 0;
            auto t0 = std::chrono::steady_clock::now();

            auto drain_chat_evs = [&]() {
                bool wrote = false;
                for (const auto& ev : chat_evs) {
                    if (ev.kind == mi::text::OutputEventKind::REASONING_DELTA) {
                        clean_reasoning += ev.text;
                        std::fwrite(ev.text.data(), 1, ev.text.size(), stdout);
                        wrote = true;
                    } else if (ev.kind == mi::text::OutputEventKind::TEXT_DELTA) {
                        clean_content += ev.text;
                        std::fwrite(ev.text.data(), 1, ev.text.size(), stdout);
                        wrote = true;
                    }
                }
                if (wrote) std::fflush(stdout);
                chat_evs.clear();
            };

            auto emit_chat = [&](int t, bool& was_emitted) -> bool {
                was_emitted = false;
                if (is_eos_token(t, info.eos_token_ids)) return false;
                if (is_inkling) {
                    std::string raw_sp = tok.decode_token(t, false);
                    if (raw_sp == "<|content_model_end_sampling|>") return false;
                    if (raw_sp == "<|content_thinking|>") {
                        chat_fsm.enter_reasoning(chat_evs);
                        drain_chat_evs();
                        ++gen;
                        was_emitted = true;
                        return gen < eff_max_tokens;
                    }
                    if (raw_sp == "<|content_text|>") {
                        chat_fsm.enter_text(chat_evs);
                        drain_chat_evs();
                        ++gen;
                        was_emitted = true;
                        return gen < eff_max_tokens;
                    }
                    if (tok.is_special(t)) { ++gen; was_emitted = true; return gen < eff_max_tokens; }
                    std::string piece = tok.decode_token(t, true);
                    chat_fsm.feed(piece, chat_evs);
                    drain_chat_evs();
                    ++gen;
                    was_emitted = true;
                    return gen < eff_max_tokens;
                }
                std::string piece = tok.decode_token(t, true);
                chat_fsm.feed(piece, chat_evs);
                drain_chat_evs();
                ++gen;
                was_emitted = true;
                return gen < eff_max_tokens;
            };

            bool first_emitted = false;
            bool keep = (eff_max_tokens > 0) ? emit_chat(next_tok, first_emitted) : false;
            std::vector<int> batch;
            const int spec_max_batch = std::max(8, model->mtp_depth() + 1);
            while (keep) {
                if (model->position() >= info.max_seq_len) break;
                sampler.observe(next_tok);
                const int rem_toks = eff_max_tokens - gen;
                const bool allow_spec = is_inkling ? (rem_toks >= spec_max_batch) : (rem_toks >= 2);
                if (allow_spec && sampler.is_greedy() && model->has_mtp()) {
                    model->set_max_spec_tokens(rem_toks);
                    batch.clear();
                    StepStats ms{};
                    model->forward_mtp_greedy(next_tok, batch, &ms);
                    mtp_acc += ms.mtp_accepted;
                    mtp_dft += ms.mtp_drafted;
                    cached_ids.push_back(next_tok);
                    for (size_t j = 0; j < batch.size(); ++j) {
                        if (j + 1 < batch.size()) sampler.observe(batch[j]);
                        bool emitted_j = false;
                        keep = emit_chat(batch[j], emitted_j);
                        if (emitted_j && j + 1 < batch.size()) cached_ids.push_back(batch[j]);
                        if (!keep) break;
                    }
                    if (batch.empty()) break;
                    next_tok = batch.back();
                } else if (allow_spec && !sampler.is_greedy() && model->supports_mtp_sampled()) {
                    model->set_max_spec_tokens(rem_toks);
                    batch.clear();
                    StepStats ms{};
                    model->forward_mtp_sampled(next_tok, sampler, batch, &ms);
                    mtp_acc += ms.mtp_accepted;
                    mtp_dft += ms.mtp_drafted;
                    cached_ids.push_back(next_tok);
                    for (size_t j = 0; j < batch.size(); ++j) {
                        bool emitted_j = false;
                        keep = emit_chat(batch[j], emitted_j);
                        if (emitted_j && j + 1 < batch.size()) cached_ids.push_back(batch[j]);
                        if (!keep) break;
                    }
                    if (batch.empty()) break;
                    next_tok = batch.back();
                } else if (sampler.is_greedy()) {
                    cached_ids.push_back(next_tok);
                    next_tok = model->forward_greedy(next_tok);
                    bool emitted_n = false;
                    keep = emit_chat(next_tok, emitted_n);
                } else {
                    cached_ids.push_back(next_tok);
                    const float* lg = model->forward(&next_tok, 1);
                    next_tok = sampler.sample(lg, info.vocab_size);
                    bool emitted_n = false;
                    keep = emit_chat(next_tok, emitted_n);
                }
            }
            model->set_max_spec_tokens(0);
            chat_fsm.flush(chat_evs);
            drain_chat_evs();
            if (static_cast<int>(cached_ids.size()) != model->position()) {
                cached_ids.clear();
                sampler.reset(sc.seed);
            } else if (cached_ids.size() >= 32) {
                model->save_ram_snapshot(cached_ids, {}, /*pin_priority=*/1);
            }
            const size_t min_chat_save_toks = std::max<size_t>(64u, static_cast<size_t>(min_disk_cache_tokens));
            if (disk_cache.enabled() && cached_ids.size() >= min_chat_save_toks &&
                static_cast<int>(cached_ids.size()) == model->position()) {
                disk_cache.save(*model, cached_ids);
            }
            sampler_observed_len = cached_ids.size();

            auto t1 = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(t1 - t0).count();
            std::printf("\n");
            std::fprintf(stderr, "[prefill +%d tok in %.0fms | %d tok @ %.1f tok/s",
                         static_cast<int>(ids.size()) - start_idx, pf.gpu_ms, gen,
                         (gen > 1 && dt > 0) ? ((gen - 1) / dt) : 0.0);
            if (mtp_dft > 0) {
                std::fprintf(stderr, " | spec %d/%d", mtp_acc, mtp_dft);
            }
            std::fprintf(stderr, "]\n");

            // Trim edge newlines on reasoning for Qwen chat history parity with the cached prefix.
            if (!is_inkling) {
                size_t a = 0;
                while (a < clean_reasoning.size() && (clean_reasoning[a] == '\n' || clean_reasoning[a] == '\r')) ++a;
                if (a > 0) clean_reasoning.erase(0, a);
                while (!clean_reasoning.empty() && (clean_reasoning.back() == '\n' || clean_reasoning.back() == '\r')) {
                    clean_reasoning.pop_back();
                }
            }
            history.push_back(ChatMessage{"assistant", std::move(clean_content), std::move(clean_reasoning), {}, {}, {}, {}});
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        print_usage();
        return 0;
    }
    if (cmd == "-V" || cmd == "--version" || cmd == "version") {
        print_version();
        return 0;
    }

    try {
        Cli cli;
        cli.cmd = cmd;
        if (!cli.parse_args(argc, argv)) return 1;
        if (cli.show_help) return 0;
        if (cli.cmd == "build-ane") return cli.build_ane();
        return cli.run_command();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal: %s\n", ex.what());
        return 1;
    }
}
