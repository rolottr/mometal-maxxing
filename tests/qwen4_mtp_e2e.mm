// Qwen4-35B-A3B speculative decoding harness: greedy decoding with or without the MTP head, token ids written to files
// for comparison between the two runs. Not a ctest: it loads the whole model.
//
//   qwen4_mtp_e2e [--ane PACK_DIR [--ane-min N]] MODEL_DIR MTP OUT_DIR N PROMPT...
//
// --ane runs prefill with the input projections on the Neural Engine (as qwen4_e2e).
// MTP is the MTP head directory (or "off": plain one-token greedy steps). Each PROMPT is either a directory holding
// prefill_tokens.i32 (a reference dump prompt, used as is) or a text file (one user message, chat template applied with
// reasoning effort none, as `mometal run` does). For each prompt it prefills, decodes N tokens greedily (stopping at an
// EOS token), and writes OUT_DIR/<name>.i32 (int32 [n]: the generated ids, the first one the prefill argmax). One line
// per prompt on stdout: tokens, decode time and tok/s, and with MTP the accepted / drafted counts.
// MOMETAL_QWEN4_E2E_REPEAT=r runs every prompt r times and reports each run (the ids of the last run are written);
// MOMETAL_QWEN4_MTP_DEPTH=k sets the draft tokens per round. MOMETAL_QWEN4_E2E_TEMP=t samples at temperature t
// (top-k 40, top-p 0.95, seed 42 per run) instead of greedy decoding, with forward_mtp_sampled when MTP is on.
#import <Foundation/Foundation.h>

#include "metal_ctx.hpp"
#include "qwen4.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<int> read_i32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamsize n = f.tellg();
    std::vector<int> v(static_cast<size_t>(n / 4));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), n);
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    mi::Qwen4AneConfig ane;
    while (argc > 2 && (std::string(argv[1]) == "--ane" || std::string(argv[1]) == "--ane-min")) {
        if (std::string(argv[1]) == "--ane") ane.dir = argv[2];
        else ane.min_tokens = std::atoi(argv[2]);
        argv += 2;
        argc -= 2;
    }
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s [--ane PACK_DIR [--ane-min N]] MODEL_DIR MTP|off OUT_DIR N PROMPT...\n", argv[0]);
        return 2;
    }
    try {
        @autoreleasepool {
            namespace fs = std::filesystem;
            const std::string model_dir = argv[1], mtp = argv[2], out_dir = argv[3];
            const int N = std::atoi(argv[4]);
            const char* rep_env = std::getenv("MOMETAL_QWEN4_E2E_REPEAT");
            const int repeat = rep_env != nullptr ? std::max(1, std::atoi(rep_env)) : 1;
            fs::create_directories(out_dir);
            mi::MetalContext ctx;
            const char* depth_env = std::getenv("MOMETAL_QWEN4_MTP_DEPTH");
            mi::Qwen4Model model(ctx, model_dir, mi::Qwen4Model::kDefaultMaxContext, ane, mtp == "off" ? "" : mtp,
                                 depth_env != nullptr ? std::atoi(depth_env) : 0);
            mi::Tokenizer tok;
            tok.load(model_dir, model.info().arch);
            const std::vector<int>& eos = model.info().eos_token_ids;
            for (int a = 5; a < argc; ++a) {
                const fs::path p = argv[a];
                std::vector<int> prompt;
                std::string name;
                if (fs::is_directory(p)) {
                    prompt = read_i32((p / "prefill_tokens.i32").string());
                    name = p.filename().string();
                } else {
                    std::ifstream f(p);
                    std::stringstream ss;
                    ss << f.rdbuf();
                    prompt = tok.encode_chat_template({mi::ChatMessage{"user", ss.str(), {}, {}, {}, {}, {}, false}}, true, "none");
                    name = p.stem().string();
                }
                const char* temp_env = std::getenv("MOMETAL_QWEN4_E2E_TEMP");
                const float temp = temp_env != nullptr ? std::strtof(temp_env, nullptr) : 0.0f;
                for (int r = 0; r < repeat; ++r) {
                    model.reset();
                    mi::SamplerConfig sc;
                    sc.temperature = temp;
                    mi::Sampler sampler(sc);
                    int t = -1;
                    auto t0 = std::chrono::steady_clock::now();
                    const float* lg0 = model.forward(prompt.data(), static_cast<int>(prompt.size()), &t);
                    if (temp > 0.0f) {
                        for (int x : prompt) sampler.observe(x);
                        t = sampler.sample(lg0, model.info().vocab_size);
                    }
                    const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    std::vector<int> ids{t};
                    mi::StepStats st{};
                    int rounds = 0;
                    t0 = std::chrono::steady_clock::now();
                    auto is_eos = [&](int x) { return std::find(eos.begin(), eos.end(), x) != eos.end(); };
                    while (static_cast<int>(ids.size()) < N && !is_eos(ids.back())) {
                        if (temp > 0.0f) sampler.observe(ids.back());
                        if (temp > 0.0f && !model.has_mtp()) {
                            const float* lg = model.forward(&ids.back(), 1, nullptr, &st);
                            ids.push_back(sampler.sample(lg, model.info().vocab_size));
                        } else if (model.has_mtp()) {
                            std::vector<int> batch;
                            model.set_max_spec_tokens(N - static_cast<int>(ids.size()));
                            if (temp > 0.0f) model.forward_mtp_sampled(ids.back(), sampler, batch, &st);
                            else model.forward_mtp_greedy(ids.back(), batch, &st);
                            for (int b : batch) {
                                ids.push_back(b);
                                if (is_eos(b)) break;
                            }
                        } else {
                            ids.push_back(model.forward_greedy(ids.back(), &st));
                        }
                        ++rounds;
                    }
                    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    const int gen = static_cast<int>(ids.size()) - 1;
                    std::printf("%s run %d: prompt %zu, prefill %.0f ms, decode %d tokens in %.1f ms (%.2f tok/s), %d rounds",
                                name.c_str(), r, prompt.size(), pf_ms, gen, dec_ms, gen > 0 ? gen / (dec_ms / 1000.0) : 0.0, rounds);
                    if (st.mtp_drafted > 0)
                        std::printf(", accepted %d / %d drafted (%.1f%%), %.2f tokens per round", st.mtp_accepted, st.mtp_drafted,
                                    100.0 * st.mtp_accepted / st.mtp_drafted, double(gen) / std::max(1, rounds));
                    std::printf("\n");
                    std::fflush(stdout);
                    if (r + 1 == repeat) {
                        std::ofstream o(out_dir + "/" + name + ".i32", std::ios::binary);
                        o.write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(ids.size() * 4));
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4_mtp_e2e: %s\n", e.what());
        return 1;
    }
    return 0;
}
