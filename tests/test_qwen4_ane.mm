// Qwen4-35B-A3B input projections on the Neural Engine against the GPU's own 4-bit projections. Builds the ANE packs of
// layer 0 (Gated DeltaNet: in_proj_qkv + in_proj_z) and layer 3 (attention: q_proj + k_proj + v_proj) of the real model
// in both formats (f16, i8) into a temporary directory with mi::build_ane_linear_packs, checks that
// verify_ane_linear_packs accepts them, loads them with q4m::AneProj and runs them as the prefill does: the GPU writes
// the input plane (kgen_ane transpose), signals the ANE, waits for its event and reads the output plane back to float32
// rows. The result is compared with Branches::encode_linear on the same half inputs: the mlx-lm float32 activations
// L<i>.attn_hc.mixed of p_chat (31 rows, one partial sub-block) and 300 random rows (two sub-blocks), in both slots.
// Bars (relative L2 error against the GPU): f16 2e-3 (the ANE's FP16 output rounding: about 3e-4), i8 3e-2 (int8 per
// output row requantizes the weights: about 5e-3 on the reference activations, 1.6e-2 on random rows).
// Also checks the bundles' integrity sum (f16): 4 MB of changed weights, and a sum file from before the full-weight
// hash, are rejected by ane_linear_bundle_check, verify_ane_linear_packs and AneProj.
// Loads the weights of these two layers only. Uses the GPU and the ANE.
//
// Run: build/test_qwen4_ane MODEL_DIR REFDUMP_F32_DIR (tests/qwen4_ref_test.sh passes them from MOMETAL_QWEN4_REF).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ane_builder.hpp"
#include "metal_ctx.hpp"
#include "qwen4.hpp"
#include "qwen4_ane.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const size_t bytes = static_cast<size_t>(f.tellg());
    std::vector<float> v(bytes / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
    return v;
}

double rel_l2(const float* a, const float* ref, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL_DIR REFDUMP_F32_DIR\n", argv[0]);
        return 2;
    }
    const std::string model_dir = argv[1], ref = std::string(argv[2]) + "/p_chat";
    int failures = 0;
    try {
        @autoreleasepool {
            mi::MetalContext ctx;
            id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
            id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
            mi::SafetensorsStore st;
            st.load_dir_only(ctx.device(), model_dir, {"model.layers.0.", "model.layers.3."}, true, true);
            const q4m::GdnWeights gw = q4m::load_gdn(st, "model.layers.0.linear_attn");
            const q4m::AttnWeights aw = q4m::load_attn(st, "model.layers.3.self_attn");
            q4m::BranchDims bd;
            q4m::Branches br;
            br.init(dev, bd, {&gw.qkv, &gw.z, &gw.out, &aw.q, &aw.k, &aw.v, &aw.o}, nullptr, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs());
            const uint32_t D = bd.D, out_in = gw.out.in;
            const std::vector<const q4m::Q4W*> gdn_w = {&gw.qkv, &gw.z}, attn_w = {&aw.q, &aw.k, &aw.v};
            uint32_t gdn_out = 0, attn_out = 0;
            for (const q4m::Q4W* w : gdn_w) gdn_out += w->out;
            for (const q4m::Q4W* w : attn_w) attn_out += w->out;
            const uint32_t ch[q4m::AneProj::PLANES] = {D, gdn_out, attn_out, D, out_in};
            const uint32_t max_rows = 512;

            // Inputs: the reference activations of p_chat (31 rows), and 300 unit-variance random rows.
            std::vector<std::vector<float>> inputs(2);
            inputs[0] = read_f32(ref + "/L0.attn_hc.mixed.f32");
            if (inputs[0].empty() || inputs[0].size() % D != 0) throw std::runtime_error("bad L0.attn_hc.mixed.f32");
            const std::vector<float> in3 = read_f32(ref + "/L3.attn_hc.mixed.f32");
            std::mt19937 rng(7);
            std::normal_distribution<float> nd(0.f, 1.f);
            inputs[1].resize(size_t(300) * D);
            for (float& v : inputs[1]) v = nd(rng);

            id<MTLBuffer> xb = [dev newBufferWithLength:size_t(max_rows) * std::max(D, out_in) * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> yg = [dev newBufferWithLength:size_t(max_rows) * gdn_out * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ya = [dev newBufferWithLength:size_t(max_rows) * gdn_out * 4 options:MTLResourceStorageModeShared];

            const std::string dir = std::filesystem::temp_directory_path().string() + "/mometal_test_qwen4_ane." + std::to_string(getpid());
            for (const char* fmt : {"f16", "i8"}) {
                const double bar = std::string(fmt) == "f16" ? 2e-3 : 3e-2;
                mi::AneLinearBuildOptions lo;
                lo.model_dir = model_dir;
                lo.out_dir = dir + "/" + fmt;
                lo.format = fmt;
                lo.rows = 256;
                lo.packs.resize(4);
                lo.packs[0].name = "L0_in";
                lo.packs[0].tensors = {"model.layers.0.linear_attn.in_proj_qkv", "model.layers.0.linear_attn.in_proj_z"};
                lo.packs[1].name = "L1_in";
                lo.packs[1].tensors = {"model.layers.3.self_attn.q_proj", "model.layers.3.self_attn.k_proj", "model.layers.3.self_attn.v_proj"};
                lo.packs[2].name = "L0_out";
                lo.packs[2].tensors = {"model.layers.0.linear_attn.out_proj"};
                lo.packs[3].name = "L1_out";
                lo.packs[3].tensors = {"model.layers.3.self_attn.o_proj"};
                const mi::AneBuildResult b = mi::build_ane_linear_packs(lo);
                if (!b.ok) throw std::runtime_error(std::string("build ") + fmt + ": " + b.error);
                std::string why;
                lo.out_dir.clear();
                if (!mi::verify_ane_linear_packs(lo, dir + "/" + fmt, &why)) {
                    std::printf("FAIL %s: verify_ane_linear_packs rejects the packs it just built (%s)\n", fmt, why.c_str());
                    ++failures;
                }
                if (std::string(fmt) == "f16") {
                    // Integrity sum: 4 MB of weight.bin rewritten at a sixth of its size (away from its start, thirds and
                    // end), and a sum file in the format before full-weight hashing, must each be rejected before CoreML.
                    const std::string mlc = dir + "/f16/L0_in_f16.mlmodelc", wpath = mlc + "/weights/weight.bin";
                    const uintmax_t wsize = std::filesystem::file_size(wpath);
                    const size_t at = static_cast<size_t>(wsize / 6), n = size_t(4) << 20;
                    std::vector<char> keep(n), bad(n);
                    {
                        std::fstream f(wpath, std::ios::in | std::ios::out | std::ios::binary);
                        f.seekg(static_cast<std::streamoff>(at));
                        f.read(keep.data(), static_cast<std::streamsize>(n));
                        for (size_t i = 0; i < n; ++i) bad[i] = static_cast<char>(keep[i] ^ 0x5A);
                        f.seekp(static_cast<std::streamoff>(at));
                        f.write(bad.data(), static_cast<std::streamsize>(n));
                    }
                    bool threw = false;
                    try {
                        q4m::AneProj bad_proj(dev, dir + "/f16", "f16", {false, true}, ch, static_cast<int>(max_rows));
                    } catch (const std::exception&) {
                        threw = true;
                    }
                    std::string why2;
                    const bool rejected = !mi::ane_linear_bundle_check(mlc, &why2) && !mi::verify_ane_linear_packs(lo, dir + "/f16") && threw;
                    std::printf("%s f16  4 MB of L0 weight.bin changed at byte %zu of %ju: rejected by the bundle check, "
                                "verify_ane_linear_packs and AneProj (%s)\n", rejected ? "ok  " : "FAIL", at, wsize, why2.c_str());
                    if (!rejected) ++failures;
                    {
                        std::fstream f(wpath, std::ios::in | std::ios::out | std::ios::binary);
                        f.seekp(static_cast<std::streamoff>(at));
                        f.write(keep.data(), static_cast<std::streamsize>(n));
                    }
                    const std::string sum_path = mlc + "/mometal.sum";
                    std::string sum;
                    {
                        std::ifstream f(sum_path, std::ios::binary);
                        sum.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                    }
                    const bool restored = mi::ane_linear_bundle_check(mlc);
                    {
                        std::ofstream f(sum_path, std::ios::binary | std::ios::trunc);
                        f << "e16a98ee236bdc72";   // 16 hex digits: the earlier sampled sum's format
                    }
                    why2.clear();
                    const bool old_rejected = !mi::ane_linear_bundle_check(mlc, &why2);
                    {
                        std::ofstream f(sum_path, std::ios::binary | std::ios::trunc);
                        f << sum;
                    }
                    std::printf("%s f16  restored weights pass the check again; a sum in the earlier format is rejected (%s)\n",
                                restored && old_rejected ? "ok  " : "FAIL", why2.c_str());
                    if (!restored || !old_rejected) ++failures;
                }
                q4m::AneProj ane(dev, dir + "/" + fmt, fmt, {false, true}, ch, static_cast<int>(max_rows));
                const uint32_t R = static_cast<uint32_t>(ane.rows());
                for (int layer = 0; layer < 2; ++layer) {
                    const std::vector<const q4m::Q4W*>& ws = layer ? attn_w : gdn_w;
                    const uint32_t O = layer ? attn_out : gdn_out;
                    const q4m::AneProj::Plane plane = layer ? q4m::AneProj::OUT_ATTN : q4m::AneProj::OUT_GDN;
                    for (int in = 0; in < 2; ++in) {
                        const std::vector<float>& xin = (in == 0 && layer == 1) ? in3 : inputs[size_t(in)];
                        const uint32_t M = static_cast<uint32_t>(xin.size() / D);
                        __fp16* xh = static_cast<__fp16*>([xb contents]);
                        for (size_t i = 0; i < size_t(M) * D; ++i) xh[i] = static_cast<__fp16>(xin[i]);
                        const int nsub = static_cast<int>((M + R - 1) / R);
                        for (int slot = 0; slot < q4m::AneProj::kSlots; ++slot) {
                            // GPU reference: each of the pack's tensors, then side by side in yg.
                            std::vector<id<MTLBuffer>> part;
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            for (const q4m::Q4W* w : ws) {
                                part.push_back([dev newBufferWithLength:size_t(M) * w->out * 4 options:MTLResourceStorageModeShared]);
                                br.encode_linear(enc, *w, xb, 0, part.back(), 0, M);
                            }
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            uint32_t o0 = 0;
                            for (size_t t = 0; t < ws.size(); ++t) {
                                const float* src = static_cast<const float*>([part[t] contents]);
                                float* g = static_cast<float*>([yg contents]);
                                for (uint32_t m = 0; m < M; ++m)
                                    std::memcpy(g + size_t(m) * O + o0, src + size_t(m) * ws[t]->out, ws[t]->out * 4);
                                o0 += ws[t]->out;
                            }
                            cb = [queue commandBuffer];
                            enc = [cb computeCommandEncoder];
                            // ANE: x -> plane, signal, wait for the pack, plane -> float32 rows.
                            for (int s = 0; s < nsub; ++s) {
                                const uint32_t m0 = uint32_t(s) * R, rows = std::min(R, M - m0);
                                br.encode_transpose(enc, false, xb, size_t(m0) * D * 2, D, ane.buffer(q4m::AneProj::IN_X, slot, s), 0,
                                                    ane.stride(q4m::AneProj::IN_X), rows, D);
                            }
                            [enc endEncoding];
                            const uint64_t gv = ane.next_gpu_value(slot), av = ane.next_ane_value(slot);
                            [cb encodeSignalEvent:(id<MTLSharedEvent>)ane.gpu_event(slot) value:gv];
                            ane.submit(layer, slot, nsub, gv, av);
                            [cb encodeWaitForEvent:(id<MTLSharedEvent>)ane.ane_event(slot) value:av];
                            enc = [cb computeCommandEncoder];
                            for (int s = 0; s < nsub; ++s) {
                                const uint32_t m0 = uint32_t(s) * R, rows = std::min(R, M - m0);
                                br.encode_transpose(enc, true, ane.buffer(plane, slot, s), 0, ane.stride(plane), ya, size_t(m0) * O * 4, O, O, rows);
                            }
                            [enc endEncoding];
                            [cb commit];
                            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                            while (cb.status != MTLCommandBufferStatusCompleted && cb.status != MTLCommandBufferStatusError &&
                                   std::chrono::steady_clock::now() < deadline)
                                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            if (cb.status != MTLCommandBufferStatusCompleted) {
                                ane.release_waits();
                                [cb waitUntilCompleted];
                                throw std::runtime_error("ANE round trip did not complete");
                            }
                            if (const std::string e = ane.take_error(); !e.empty()) throw std::runtime_error("ANE: " + e);
                            const double err = rel_l2(static_cast<const float*>([ya contents]), static_cast<const float*>([yg contents]),
                                                      size_t(M) * O);
                            const bool ok = std::isfinite(err) && err <= bar;
                            if (!ok) ++failures;
                            std::printf("%s %-4s L%d (%s) %3u rows slot %d: rel L2 vs GPU %.2e (bar %.0e)\n", ok ? "ok  " : "FAIL", fmt,
                                        layer ? 3 : 0, layer ? "attention q,k,v" : "GDN qkv,z", M, slot, err, bar);
                        }
                    }
                    // Also check L<i>_out (K=4096 split into 2x2048 in MIL) on 300 random rows.
                    const q4m::Q4W& ow = layer ? aw.o : gw.out;
                    const uint32_t M = 300u;
                    __fp16* xh = static_cast<__fp16*>([xb contents]);
                    for (size_t i = 0; i < size_t(M) * out_in; ++i) xh[i] = static_cast<__fp16>(nd(rng));
                    const int nsub = static_cast<int>((M + R - 1) / R);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    br.encode_linear(enc, ow, xb, 0, yg, 0, M);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    for (int s = 0; s < nsub; ++s) {
                        const uint32_t m0 = uint32_t(s) * R, rows = std::min(R, M - m0);
                        br.encode_transpose(enc, false, xb, size_t(m0) * out_in * 2, out_in, ane.buffer(q4m::AneProj::IN_OUT, 0, s), 0,
                                            ane.stride(q4m::AneProj::IN_OUT), rows, out_in);
                    }
                    [enc endEncoding];
                    const uint64_t gv = ane.next_gpu_value(0), av = ane.next_ane_value(0);
                    [cb encodeSignalEvent:(id<MTLSharedEvent>)ane.gpu_event(0) value:gv];
                    ane.submit(layer, 0, nsub, gv, av, q4m::AneProj::PACK_OUT);
                    [cb encodeWaitForEvent:(id<MTLSharedEvent>)ane.ane_event(0) value:av];
                    enc = [cb computeCommandEncoder];
                    for (int s = 0; s < nsub; ++s) {
                        const uint32_t m0 = uint32_t(s) * R, rows = std::min(R, M - m0);
                        br.encode_transpose(enc, true, ane.buffer(q4m::AneProj::OUT_D, 0, s), 0, ane.stride(q4m::AneProj::OUT_D), ya,
                                            size_t(m0) * D * 4, D, D, rows);
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (const std::string e = ane.take_error(); !e.empty()) throw std::runtime_error("ANE out: " + e);
                    const double err = rel_l2(static_cast<const float*>([ya contents]), static_cast<const float*>([yg contents]),
                                              size_t(M) * D);
                    const bool ok = ane.has_out() && std::isfinite(err) && err <= bar;
                    if (!ok) ++failures;
                    std::printf("%s %-4s L%d (%s) %3u rows: rel L2 vs GPU %.2e (bar %.0e)\n", ok ? "ok  " : "FAIL", fmt,
                                layer ? 3 : 0, layer ? "attention o_proj" : "GDN out_proj", M, err, bar);
                }
            }
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s\n", failures ? "test_qwen4_ane: FAILED" : "test_qwen4_ane: passed");
    return failures ? 1 : 0;
}
