// A prebuilt Qwen4 ANE pack directory (mometal build-ane / the prefill's pack cache) against the GPU's own weights:
// checks that verify_ane_linear_packs accepts it for the model (metadata: model fingerprint, format, rows, pack plan;
// every bundle's integrity sum), loads the packs of layers 0..3 with q4m::AneProj exactly as the prefill does (channel
// counts as in qwen4_load.mm, OUT_ATTN widened by the MIL to include index_qk_proj) and runs each pack kind the way
// run_pair / run_triple do (GPU transpose into the IOSurface plane, gpu event, ANE, ane event, GPU transpose out):
//   L0_in (GDN in_proj_qkv + in_proj_z), L3_in (q, k, v, index_qk_proj), L0_out / L3_out (out_proj / o_proj, K = 4096),
//   L0_sh / L3_sh (shared expert SwiGLU MLP),
// on random rows (one partial and eight full sub-blocks), in every slot, against Branches::encode_linear on the same
// half input (the SwiGLU: gate and up on the GPU, silu * up in float on the CPU rounded to half, then down on the GPU).
// Bar: relative L2 error 3e-3 (the ANE's FP16 accumulate/output rounding is about 3e-4..1e-3).
// Loads the weights of two layers only (about 1 GB of packs, 0.5 GB of weights). Uses the GPU and the ANE.
//
// Run: build/test_qwen4_ane_packs MODEL_DIR PACK_DIR [ROWS]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ane_builder.hpp"
#include "metal_ctx.hpp"
#include "qwen4.hpp"
#include "qwen4_ane.hpp"
#include "qwen4_parts.hpp"
#include "qwen4_qsa.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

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
        std::fprintf(stderr, "usage: %s MODEL_DIR PACK_DIR [ROWS]\n", argv[0]);
        return 2;
    }
    const std::string model_dir = argv[1], pack_dir = argv[2];
    const int rows_arg = argc > 3 ? std::atoi(argv[3]) : 256;
    int failures = 0;
    try {
        @autoreleasepool {
            // 1. The directory's metadata and every bundle, as runtime.mm checks them before loading.
            mi::AneLinearBuildOptions lo;
            lo.model_dir = model_dir;
            lo.format = "f16";
            lo.rows = rows_arg;
            lo.packs = mi::qwen4_ane_linear_packs(model_dir);
            {
                const auto t0 = std::chrono::steady_clock::now();
                std::string why;
                const bool ok = mi::verify_ane_linear_packs(lo, pack_dir, &why);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("%s verify_ane_linear_packs(%zu packs, rows %d) on %s: %s (%.0f ms)\n", ok ? "ok  " : "FAIL",
                            lo.packs.size(), rows_arg, pack_dir.c_str(), ok ? "accepted" : why.c_str(), ms);
                if (!ok) ++failures;
            }

            // 2. Packs of layers 0..3 through AneProj.
            mi::MetalContext ctx;
            id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
            id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
            mi::SafetensorsStore st;
            st.load_dir_only(ctx.device(), model_dir,
                             {"model.layers.0.", "model.layers.3.", "language_model.model.layers.0.", "language_model.model.layers.3."},
                             true, true);
            if (st.has("language_model.model.layers.0.linear_attn.in_proj_qkv.weight")) st.strip_key_prefix("language_model.");
            const q4m::GdnWeights gw = q4m::load_gdn(st, "model.layers.0.linear_attn");
            const q4m::AttnWeights aw = q4m::load_attn(st, "model.layers.3.self_attn");
            q4m::QsaDims qd;
            const q4m::QsaWeights iw = q4m::load_qsa(st, "model.layers.3.self_attn.indexer", qd);
            q4m::Q4W shw[2][3];
            for (int l = 0; l < 2; ++l) {
                const std::string p = std::string("model.layers.") + (l ? "3" : "0") + ".mlp.shared_expert.";
                shw[l][0] = q4m::load_q4w(st, p + "gate_proj");
                shw[l][1] = q4m::load_q4w(st, p + "up_proj");
                shw[l][2] = q4m::load_q4w(st, p + "down_proj");
            }
            q4m::BranchDims bd;
            q4m::Branches br;
            br.init(dev, bd, {&gw.qkv, &gw.z, &gw.out, &aw.q, &aw.k, &aw.v, &aw.o, &iw.proj, &shw[0][0], &shw[0][1], &shw[0][2],
                              &shw[1][0], &shw[1][1], &shw[1][2]},
                    nullptr, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs());
            const uint32_t D = bd.D, SI = shw[0][0].out;
            const uint32_t out_in = (bd.Hv * bd.Dv == bd.Hq * bd.Dh) ? bd.Hv * bd.Dv : 0u;
            const uint32_t ch[q4m::AneProj::PLANES] = {D, bd.C() + bd.Hv * bd.Dv, 2u * bd.Hq * bd.Dh + 2u * bd.Hkv * bd.Dh, D, out_in};
            const int max_rows = 2048;
            const auto t0 = std::chrono::steady_clock::now();
            const bool skip_chk = std::getenv("MOMETAL_TEST_ANE_SKIP_CHECK") != nullptr;
            q4m::AneProj ane(dev, pack_dir, "f16", {false, false, false, true}, ch, max_rows, skip_chk);
            const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const uint32_t R = static_cast<uint32_t>(ane.rows());
            const uint32_t attn_ch = ane.plane_channels(q4m::AneProj::OUT_ATTN);
            const uint32_t want_attn = aw.q.out + aw.k.out + aw.v.out + iw.proj.out;
            std::printf("%s AneProj: rows %u, subs %d, sh %d, out %d, OUT_ATTN %u channels (q,k,v,idx = %u), loaded in %.0f ms\n",
                        (ane.has_sh() && ane.has_out() && attn_ch == want_attn) ? "ok  " : "FAIL", R, ane.subs(), ane.has_sh(),
                        ane.has_out(), attn_ch, want_attn, load_ms);
            if (!(ane.has_sh() && ane.has_out() && attn_ch == want_attn)) ++failures;

            const uint32_t maxc = std::max({D, out_in, SI});
            const uint32_t maxo = std::max({ch[1], attn_ch, D, SI});
            id<MTLBuffer> xb = [dev newBufferWithLength:size_t(max_rows) * maxc * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> mb = [dev newBufferWithLength:size_t(max_rows) * SI * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> yg = [dev newBufferWithLength:size_t(max_rows) * maxo * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ya = [dev newBufferWithLength:size_t(max_rows) * maxo * 4 options:MTLResourceStorageModeShared];
            std::vector<id<MTLBuffer>> part(4);
            for (auto& p : part) p = [dev newBufferWithLength:size_t(max_rows) * maxo * 4 options:MTLResourceStorageModeShared];
            std::mt19937 rng(11);
            std::normal_distribution<float> nd(0.f, 1.f);
            auto run = [&](id<MTLCommandBuffer> cb) {
                [cb commit];
                const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                while (cb.status != MTLCommandBufferStatusCompleted && cb.status != MTLCommandBufferStatusError &&
                       std::chrono::steady_clock::now() < dl)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    ane.release_waits();
                    [cb waitUntilCompleted];
                    throw std::runtime_error("command buffer did not complete");
                }
            };
            // GPU reference of `ws` side by side into yg [M, sum out].
            auto gpu_ref = [&](const std::vector<const q4m::Q4W*>& ws, uint32_t M, uint32_t O) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (size_t t = 0; t < ws.size(); ++t) br.encode_linear(enc, *ws[t], xb, 0, part[t], 0, M);
                [enc endEncoding];
                run(cb);
                uint32_t o0 = 0;
                float* g = static_cast<float*>([yg contents]);
                for (size_t t = 0; t < ws.size(); ++t) {
                    const float* src = static_cast<const float*>([part[t] contents]);
                    for (uint32_t m = 0; m < M; ++m) std::memcpy(g + size_t(m) * O + o0, src + size_t(m) * ws[t]->out, ws[t]->out * 4);
                    o0 += ws[t]->out;
                }
            };
            auto ane_run = [&](int layer, int slot, uint32_t M, uint32_t K, q4m::AneProj::Plane in_p, q4m::AneProj::Plane out_p,
                               uint32_t O, q4m::AneProj::PackKind kind) {
                const int nsub = static_cast<int>((M + R - 1) / R);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int s = 0; s < nsub; ++s) {
                    const uint32_t m0 = uint32_t(s) * R, r = std::min(R, M - m0);
                    br.encode_transpose(enc, false, xb, size_t(m0) * K * 2, K, ane.buffer(in_p, slot, s), 0, ane.stride(in_p), r, K);
                }
                [enc endEncoding];
                const uint64_t gv = ane.next_gpu_value(slot), av = ane.next_ane_value(slot);
                [cb encodeSignalEvent:(id<MTLSharedEvent>)ane.gpu_event(slot) value:gv];
                ane.submit(layer, slot, nsub, gv, av, kind);
                [cb encodeWaitForEvent:(id<MTLSharedEvent>)ane.ane_event(slot) value:av];
                enc = [cb computeCommandEncoder];
                for (int s = 0; s < nsub; ++s) {
                    const uint32_t m0 = uint32_t(s) * R, r = std::min(R, M - m0);
                    br.encode_transpose(enc, true, ane.buffer(out_p, slot, s), 0, ane.stride(out_p), ya, size_t(m0) * O * 4, O, O, r);
                }
                [enc endEncoding];
                run(cb);
                if (const std::string e = ane.take_error(); !e.empty()) throw std::runtime_error("ANE: " + e);
            };
            const double bar = 3e-3;
            for (uint32_t M : {300u, 2048u}) {
                for (int li = 0; li < 2; ++li) {
                    const int layer = li ? 3 : 0;
                    const int slot = static_cast<int>((M + uint32_t(li)) % 3u);
                    // _in
                    {
                        __fp16* xh = static_cast<__fp16*>([xb contents]);
                        for (size_t i = 0; i < size_t(M) * D; ++i) xh[i] = static_cast<__fp16>(nd(rng));
                        std::vector<const q4m::Q4W*> ws = li ? std::vector<const q4m::Q4W*>{&aw.q, &aw.k, &aw.v, &iw.proj}
                                                             : std::vector<const q4m::Q4W*>{&gw.qkv, &gw.z};
                        uint32_t O = 0;
                        for (auto* w : ws) O += w->out;
                        gpu_ref(ws, M, O);
                        ane_run(layer, slot, M, D, q4m::AneProj::IN_X, li ? q4m::AneProj::OUT_ATTN : q4m::AneProj::OUT_GDN, O,
                                q4m::AneProj::PACK_IN);
                        const float* a = static_cast<const float*>([ya contents]);
                        const float* g = static_cast<const float*>([yg contents]);
                        const double err = rel_l2(a, g, size_t(M) * O);
                        const bool ok = std::isfinite(err) && err <= bar;
                        failures += !ok;
                        std::printf("%s L%d_in  %4u rows slot %d: rel L2 %.2e", ok ? "ok  " : "FAIL", layer, M, slot, err);
                        if (li) {   // per tensor, so a channel-order mismatch shows up by name
                            uint32_t o0 = 0;
                            const char* nm[4] = {"q", "k", "v", "idx"};
                            for (size_t t = 0; t < ws.size(); ++t) {
                                std::vector<float> av(size_t(M) * ws[t]->out), gv(av.size());
                                for (uint32_t m = 0; m < M; ++m)
                                    for (uint32_t o = 0; o < ws[t]->out; ++o) {
                                        av[size_t(m) * ws[t]->out + o] = a[size_t(m) * O + o0 + o];
                                        gv[size_t(m) * ws[t]->out + o] = g[size_t(m) * O + o0 + o];
                                    }
                                std::printf(" | %s %.2e", nm[t], rel_l2(av.data(), gv.data(), av.size()));
                                o0 += ws[t]->out;
                            }
                        }
                        std::printf("\n");
                    }
                    // _out
                    {
                        __fp16* xh = static_cast<__fp16*>([xb contents]);
                        for (size_t i = 0; i < size_t(M) * out_in; ++i) xh[i] = static_cast<__fp16>(nd(rng));
                        gpu_ref({li ? &aw.o : &gw.out}, M, D);
                        ane_run(layer, slot, M, out_in, q4m::AneProj::IN_OUT, q4m::AneProj::OUT_D, D, q4m::AneProj::PACK_OUT);
                        const double err = rel_l2(static_cast<const float*>([ya contents]), static_cast<const float*>([yg contents]),
                                                  size_t(M) * D);
                        const bool ok = std::isfinite(err) && err <= bar;
                        failures += !ok;
                        std::printf("%s L%d_out %4u rows slot %d: rel L2 %.2e\n", ok ? "ok  " : "FAIL", layer, M, slot, err);
                    }
                    // _sh
                    {
                        __fp16* xh = static_cast<__fp16*>([xb contents]);
                        for (size_t i = 0; i < size_t(M) * D; ++i) xh[i] = static_cast<__fp16>(nd(rng));
                        gpu_ref({&shw[li][0], &shw[li][1]}, M, 2 * SI);
                        const float* gu = static_cast<const float*>([yg contents]);
                        std::vector<__fp16> mid(size_t(M) * SI);
                        for (uint32_t m = 0; m < M; ++m)
                            for (uint32_t j = 0; j < SI; ++j) {
                                const float gg = gu[size_t(m) * 2 * SI + j], uu = gu[size_t(m) * 2 * SI + SI + j];
                                mid[size_t(m) * SI + j] = static_cast<__fp16>((gg / (1.f + std::exp(-gg))) * uu);
                            }
                        // ANE first (it reads xb), then the GPU down projection of the CPU mid.
                        ane_run(layer, slot, M, D, q4m::AneProj::IN_X, q4m::AneProj::OUT_D, D, q4m::AneProj::PACK_SH);
                        std::memcpy([xb contents], mid.data(), mid.size() * 2);
                        gpu_ref({&shw[li][2]}, M, D);
                        const double err = rel_l2(static_cast<const float*>([ya contents]), static_cast<const float*>([yg contents]),
                                                  size_t(M) * D);
                        const bool ok = std::isfinite(err) && err <= bar;
                        failures += !ok;
                        std::printf("%s L%d_sh  %4u rows slot %d: rel L2 %.2e\n", ok ? "ok  " : "FAIL", layer, M, slot, err);
                    }
                }
            }
            (void)mb;
            // ANE time per pack call of a full chunk (subs() sub-blocks), CPU-signalled so no GPU work is in the way.
            {
                auto ane_only = [&](int layer, q4m::AneProj::PackKind kind) {
                    std::vector<double> ms;
                    for (int it = 0; it < 7; ++it) {
                        const auto t = std::chrono::steady_clock::now();
                        const uint64_t gv = ane.next_gpu_value(0), av = ane.next_ane_value(0);
                        ane.submit(layer, 0, ane.subs(), gv, av, kind);
                        ((id<MTLSharedEvent>)ane.gpu_event(0)).signaledValue = gv;
                        while (((id<MTLSharedEvent>)ane.ane_event(0)).signaledValue < av) std::this_thread::yield();
                        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
                    }
                    if (const std::string e = ane.take_error(); !e.empty()) throw std::runtime_error("ANE: " + e);
                    std::sort(ms.begin(), ms.end());
                    return ms[ms.size() / 2];
                };
                const int tok = ane.subs() * static_cast<int>(R);
                const double g_in = ane_only(0, q4m::AneProj::PACK_IN), a_in = ane_only(3, q4m::AneProj::PACK_IN);
                const double g_out = ane_only(0, q4m::AneProj::PACK_OUT), g_sh = ane_only(0, q4m::AneProj::PACK_SH);
                const double tf = [&](double gin) {
                    const double flop = 2.0 * tok * D * ch[1];
                    return flop / (gin * 1e-3) / 1e12;
                }(g_in);
                std::printf("time %d tok (%d x %u rows): GDN in %.2f ms (%.1f TFLOPS) | attn in %.2f | out %.2f | sh %.2f ms -> "
                            "per 30 GDN + 10 attn layers %.0f ms\n",
                            tok, ane.subs(), R, g_in, tf, a_in, g_out, g_sh, 30 * (g_in + g_out + g_sh) + 10 * (a_in + g_out + g_sh));
            }
            // 3. Safety checks: strict per-slot monotonicity, abandon() never lets a stale pack overwrite IOSurface,
            //    and gpu_completion_hook() unblocks GPU waits on error without hanging.
            {
                // 3a. Non-monotonic submit rejected.
                bool mono_ok = false;
                try {
                    ane.submit(0, 0, 1, 1, 1, q4m::AneProj::PACK_IN);
                } catch (const std::logic_error&) {
                    mono_ok = true;
                }
                failures += !mono_ok;
                std::printf("%s safety: non-monotonic submit rejected\n", mono_ok ? "ok  " : "FAIL");

                // 3b. Abandon cancels queued pack before gpu_ev rises: output IOSurface sentinel must remain untouched.
                id<MTLBuffer> out_buf = (id<MTLBuffer>)ane.buffer(q4m::AneProj::OUT_D, 1, 0);
                uint16_t* raw_out = static_cast<uint16_t*>([out_buf contents]);
                const uint16_t kSentinel = 0x3C00u; // 1.0 in fp16
                raw_out[0] = kSentinel;
                raw_out[17] = kSentinel;
                const uint64_t gv = ane.next_gpu_value(1), av = ane.next_ane_value(1);
                ane.submit(0, 1, 1, gv, av, q4m::AneProj::PACK_SH);
                ane.abandon();
                const bool abandon_ok = ane.usable() && raw_out[0] == kSentinel && raw_out[17] == kSentinel &&
                                        ((id<MTLSharedEvent>)ane.ane_event(1)).signaledValue >= av;
                failures += !abandon_ok;
                std::printf("%s safety: abandon() skipped stale pack without touching IOSurface (usable=%d)\n",
                            abandon_ok ? "ok  " : "FAIL", ane.usable());

                // 3c. gpu_completion_hook() unblocks a waiting GPU command buffer on error immediately.
                const uint64_t av_hang = ane.next_ane_value(2);
                id<MTLCommandBuffer> wcb = [queue commandBuffer];
                [wcb encodeWaitForEvent:(id<MTLSharedEvent>)ane.ane_event(2) value:av_hang];
                [wcb commit];
                const auto t_hook = std::chrono::steady_clock::now();
                ane.gpu_completion_hook()(true, "synthetic gpu error");
                [wcb waitUntilCompleted];
                const double unblock_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hook).count();
                const std::string rec_err = ane.take_error();
                const bool hook_ok = (wcb.status == MTLCommandBufferStatusCompleted) && unblock_ms < 2000.0 && !rec_err.empty();
                failures += !hook_ok;
                std::printf("%s safety: gpu_completion_hook unblocked GPU wait in %.1f ms (err recorded=%d)\n",
                            hook_ok ? "ok  " : "FAIL", unblock_ms, !rec_err.empty());

                // 3d. Post-abandon recovery: a fresh submission in the new epoch still produces exact results.
                __fp16* xh = static_cast<__fp16*>([xb contents]);
                for (size_t i = 0; i < size_t(256) * out_in; ++i) xh[i] = static_cast<__fp16>(nd(rng));
                gpu_ref({&gw.out}, 256, D);
                ane_run(0, 1, 256, out_in, q4m::AneProj::IN_OUT, q4m::AneProj::OUT_D, D, q4m::AneProj::PACK_OUT);
                const double rec_l2 = rel_l2(static_cast<const float*>([ya contents]), static_cast<const float*>([yg contents]),
                                             size_t(256) * D);
                const bool rec_ok = std::isfinite(rec_l2) && rec_l2 <= bar;
                failures += !rec_ok;
                std::printf("%s safety: post-abandon recovery L0_out rel L2 %.2e\n", rec_ok ? "ok  " : "FAIL", rec_l2);
            }
        }
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s\n", failures ? "test_qwen4_ane_packs: FAILED" : "test_qwen4_ane_packs: passed");
    return failures ? 1 : 0;
}
