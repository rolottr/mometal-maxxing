// Synthetic GPU parity & rollback tests for Qwen4 tree-structured verification:
//   1. GDN Tree-WY M=16 & M=24: node-by-node parity vs sequential M=1, zero speculative state pollution,
//      standalone non-linear path commit (encode_gdn_commit_path), and fused deferred next-round commit.
//   2. Attention Tree (Dense mask_mode=1 AND Sparse QSA tail/topk/attn): node-by-node parity vs sequential M=1,
//      zero QSA ring/bkeys pollution, in-place ascending KV compaction (encode_kv_compact_path),
//      and accepted-path QSA commit (encode_qsa_commit_path) followed by follow-up M=1 decode steps.
//   3. PLE Dilated Conv1D Tree (TAPS=4, DIL=3, NS=9): node-by-node parity vs sequential M=1 and
//      non-linear accepted-path conv state commit (tfc_ple_conv_commit_path).
// Runs in < 1 second with no model weights required.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_bind.hpp"
#include "metal_ctx.hpp"
#include "mometal_fc.h"
#include "qwen4.hpp"
#include "qwen4_parts.hpp"
#include "radix_kv.hpp"
#include "tile_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name, double metric = 0.0) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s (metric=%.3e)\n", name, metric);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s (metric=%.3e)\n", name, metric);
    }
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u));
    return static_cast<uint16_t>(u >> 16);
}

uint16_t f32_to_f16(float x) {
    const _Float16 h = static_cast<_Float16>(x);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes, std::vector<id<MTLBuffer>>& keepalive) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModeShared];
    if (b == nil) throw std::runtime_error("MTLBuffer allocation failed");
    std::memset([b contents], 0, [b length]);
    keepalive.push_back(b);
    return b;
}

mi::TensorView make_bf16_vec(id<MTLDevice> dev, const std::vector<float>& vals, std::vector<id<MTLBuffer>>& keepalive) {
    id<MTLBuffer> b = make_shared(dev, vals.size() * 2u, keepalive);
    uint16_t* dst = static_cast<uint16_t*>([b contents]);
    for (size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_bf16(vals[i]);
    mi::TensorView tv;
    tv.buffer = b;
    tv.offset = 0;
    tv.nbytes = vals.size() * 2u;
    tv.dtype = mi::DType::BF16;
    tv.shape = {static_cast<int64_t>(vals.size())};
    tv.host_ptr = static_cast<const uint8_t*>([b contents]);
    return tv;
}

q4m::Q4W make_rand_q4(id<MTLDevice> dev, uint32_t out, uint32_t in, uint32_t gs, std::mt19937& rng,
                      float scale_mag, std::vector<id<MTLBuffer>>& keepalive) {
    q4m::Q4W q{};
    q.out = out;
    q.in = in;
    q.bits = 4u;
    q.group_size = gs;

    const size_t w_bytes = static_cast<size_t>(out) * (in / 2u);
    const size_t sb_elems = static_cast<size_t>(out) * (in / gs);
    const size_t sb_bytes = sb_elems * 2u;

    id<MTLBuffer> bw = make_shared(dev, w_bytes, keepalive);
    id<MTLBuffer> bs = make_shared(dev, sb_bytes, keepalive);
    id<MTLBuffer> bb = make_shared(dev, sb_bytes, keepalive);

    uint32_t* wp = static_cast<uint32_t*>([bw contents]);
    const size_t n_u32 = w_bytes / 4u;
    for (size_t i = 0; i < n_u32; ++i) wp[i] = rng();

    std::uniform_real_distribution<float> sd(0.5f * scale_mag, 1.5f * scale_mag);
    std::uniform_real_distribution<float> bd(-8.0f * scale_mag, -6.0f * scale_mag);
    uint16_t* sp = static_cast<uint16_t*>([bs contents]);
    uint16_t* bp = static_cast<uint16_t*>([bb contents]);
    for (size_t i = 0; i < sb_elems; ++i) {
        sp[i] = f32_to_bf16(sd(rng));
        bp[i] = f32_to_bf16(bd(rng));
    }

    auto fill_tv = [](id<MTLBuffer> b, size_t nbytes, mi::DType dt, std::vector<int64_t> shp) {
        mi::TensorView tv;
        tv.buffer = b;
        tv.offset = 0;
        tv.nbytes = nbytes;
        tv.dtype = dt;
        tv.shape = std::move(shp);
        tv.host_ptr = static_cast<const uint8_t*>([b contents]);
        return tv;
    };
    q.w = fill_tv(bw, w_bytes, mi::DType::U32, {out, in / 8u});
    q.s = fill_tv(bs, sb_bytes, mi::DType::BF16, {out, in / gs});
    q.b = fill_tv(bb, sb_bytes, mi::DType::BF16, {out, in / gs});
    return q;
}

void run_cb(id<MTLCommandQueue> queue, const std::function<void(id<MTLComputeCommandEncoder>)>& fn) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    fn(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error(std::string("GPU command buffer failed: ") +
                                 (cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown"));
    }
}

q4m::VerifyTree make_branching_tree(uint32_t M) {
    // Rich branching tree for M=16 or M=24 with multiple forks at depths 0..4 and max depth up to 6.
    static constexpr int32_t kPar24[24] = {
        -1,  0,  0,  0,  // 0 (d=0), 1..3 (d=1)
         1,  1,  2,  2,  // 4,5 (d=2 under 1), 6,7 (d=2 under 2)
         3,  4,  4,  6,  // 8 (d=2 under 3), 9,10 (d=3 under 4), 11 (d=3 under 6)
         7,  9, 11, 13,  // 12 (d=3 under 7), 13 (d=4 under 9), 14 (d=4 under 11), 15 (d=5 under 13)
        14, 15,  5,  8,  // 16 (d=5 under 14), 17 (d=6 under 15), 18 (d=3 under 5), 19 (d=3 under 8)
        10, 12, 16, 18   // 20 (d=4 under 10), 21 (d=4 under 12), 22 (d=6 under 16), 23 (d=4 under 18)
    };
    q4m::VerifyTree t{};
    t.n_nodes = M;
    for (uint32_t i = 0; i < M; ++i) t.parent[i] = kPar24[i];
    t.finalize();
    return t;
}

double max_abs_diff_f32(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (!std::isfinite(d)) return 1e9;
        if (d > m) m = d;
    }
    return m;
}

void test_gdn_and_attn_trees(mi::MetalContext& ctx) {
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
    std::vector<id<MTLBuffer>> keepalive;
    std::mt19937 rng(202604);

    // Compact synthetic Qwen4 dimensions satisfying all kernel alignment predicates:
    //   D=256, Hk=2, Hv=8, Dk=128, Dv=128, C=1536, Hq=4, Hkv=2, Dh=256, rotary=64,
    //   QSA: IH=4, ID=128, compress=4, topk=4 (so sparse QSA triggers once base_pos >= 20!).
    q4m::BranchDims bd{};
    bd.D = 256;
    bd.Hk = 2;
    bd.Hv = 8;
    bd.Dk = 128;
    bd.Dv = 128;
    bd.conv_kernel = 4;
    bd.Hq = 4;
    bd.Hkv = 2;
    bd.Dh = 256;
    bd.rotary_dim = 64;
    bd.rope_theta = 1e6f;
    bd.eps = 1e-6f;
    bd.gate_sigmoid = true;
    bd.max_rows = 64;
    bd.kv_capacity = 128;
    bd.hc = 4;
    bd.kv_bits = 16;
    bd.paged_kv = false;
    bd.bkeys_f16 = false;
    bd.qsa = true;
    bd.q4_group_size = 64;
    bd.qsa_dims.D = bd.D;
    bd.qsa_dims.IH = 4;
    bd.qsa_dims.ID = 128;
    bd.qsa_dims.compress = 4;
    bd.qsa_dims.topk = 4;
    bd.qsa_dims.Hq = bd.Hq;
    bd.qsa_dims.Hkv = bd.Hkv;
    bd.qsa_dims.Dh = bd.Dh;
    bd.qsa_dims.rotary_dim = bd.rotary_dim;
    bd.qsa_dims.rope_theta = bd.rope_theta;
    bd.qsa_dims.eps = bd.eps;
    bd.qsa_dims.max_rows = bd.max_rows;
    bd.qsa_dims.kv_bits = bd.kv_bits;
    bd.qsa_dims.paged = bd.paged_kv;
    bd.qsa_dims.bkeys_f16 = bd.bkeys_f16;

    const float sc = 0.02f;
    q4m::GdnWeights gw{};
    gw.qkv = make_rand_q4(dev, bd.C(), bd.D, bd.q4_group_size, rng, sc, keepalive);
    gw.z   = make_rand_q4(dev, bd.Hv * bd.Dv, bd.D, bd.q4_group_size, rng, sc, keepalive);
    gw.a   = make_rand_q4(dev, bd.Hv, bd.D, bd.q4_group_size, rng, sc, keepalive);
    gw.b   = make_rand_q4(dev, bd.Hv, bd.D, bd.q4_group_size, rng, sc, keepalive);
    gw.out = make_rand_q4(dev, bd.D, bd.Hv * bd.Dv, bd.q4_group_size, rng, sc, keepalive);
    {
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<float> cw(static_cast<size_t>(bd.C()) * bd.conv_kernel);
        for (float& v : cw) v = nd(rng);
        gw.conv_w = make_bf16_vec(dev, cw, keepalive);

        std::vector<float> alog(bd.Hv, -1.5f), dtb(bd.Hv, -0.5f), nrm(bd.Dv, 1.0f);
        for (uint32_t i = 0; i < bd.Hv; ++i) { alog[i] = -1.2f - 0.1f * float(i); dtb[i] = -0.3f + 0.05f * float(i); }
        for (uint32_t i = 0; i < bd.Dv; ++i) nrm[i] = 0.8f + 0.4f * (float(i % 7) / 6.0f);
        gw.A_log = make_bf16_vec(dev, alog, keepalive);
        gw.dt_bias = make_bf16_vec(dev, dtb, keepalive);
        gw.norm = make_bf16_vec(dev, nrm, keepalive);
    }

    q4m::AttnWeights aw{};
    aw.q = make_rand_q4(dev, 2u * bd.Hq * bd.Dh, bd.D, bd.q4_group_size, rng, sc, keepalive);
    aw.k = make_rand_q4(dev, bd.Hkv * bd.Dh, bd.D, bd.q4_group_size, rng, sc, keepalive);
    aw.v = make_rand_q4(dev, bd.Hkv * bd.Dh, bd.D, bd.q4_group_size, rng, sc, keepalive);
    aw.o = make_rand_q4(dev, bd.D, bd.Hq * bd.Dh, bd.q4_group_size, rng, sc, keepalive);
    aw.idx.proj = make_rand_q4(dev, (bd.qsa_dims.IH + 1u) * bd.qsa_dims.ID, bd.D, bd.q4_group_size, rng, sc, keepalive);
    {
        // proj_k is the last ID rows of proj (same layout as load_attn).
        aw.idx.proj_k = aw.idx.proj;
        const size_t lo = static_cast<size_t>(bd.qsa_dims.IH) * bd.qsa_dims.ID;
        const size_t wrow = bd.D / 2u, srow = (bd.D / bd.q4_group_size) * 2u;
        aw.idx.proj_k.w.offset += lo * wrow;
        aw.idx.proj_k.w.nbytes = static_cast<size_t>(bd.qsa_dims.ID) * wrow;
        aw.idx.proj_k.s.offset += lo * srow;
        aw.idx.proj_k.s.nbytes = static_cast<size_t>(bd.qsa_dims.ID) * srow;
        aw.idx.proj_k.b.offset += lo * srow;
        aw.idx.proj_k.b.nbytes = static_cast<size_t>(bd.qsa_dims.ID) * srow;
        aw.idx.proj_k.out = bd.qsa_dims.ID;

        std::vector<float> qn(bd.Dh, 1.0f), kn(bd.Dh, 1.0f), iqn(bd.qsa_dims.ID, 1.0f), ikn(bd.qsa_dims.ID, 1.0f);
        for (uint32_t i = 0; i < bd.Dh; ++i) { qn[i] = 0.9f + 0.2f * float(i % 5) / 4.0f; kn[i] = 1.1f - 0.15f * float(i % 4) / 3.0f; }
        for (uint32_t i = 0; i < bd.qsa_dims.ID; ++i) { iqn[i] = 0.95f + 0.1f * float(i % 3); ikn[i] = 1.05f - 0.05f * float(i % 3); }
        aw.q_norm = make_bf16_vec(dev, qn, keepalive);
        aw.k_norm = make_bf16_vec(dev, kn, keepalive);
        aw.idx.q_ln = make_bf16_vec(dev, iqn, keepalive);
        aw.idx.k_ln = make_bf16_vec(dev, ikn, keepalive);
    }

    std::vector<const q4m::Q4W*> linears = {
        &gw.qkv, &gw.z, &gw.a, &gw.b, &gw.out,
        &aw.q, &aw.k, &aw.v, &aw.o, &aw.idx.proj, &aw.idx.proj_k
    };
    q4m::Branches br;
    br.init(dev, bd, linears, nullptr, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs(), &ctx);

    std::normal_distribution<float> xdist(0.0f, 0.5f);
    auto fill_half_rows = [&](id<MTLBuffer> b, uint32_t rows) {
        __fp16* p = static_cast<__fp16*>([b contents]);
        for (size_t i = 0; i < static_cast<size_t>(rows) * bd.D; ++i) p[i] = static_cast<__fp16>(xdist(rng));
    };

    // =========================================================================
    // TEST 1: GDN Tree-WY M=16 & M=24 + Standalone & Fused Non-Linear Path Commit
    // =========================================================================
    {
        const uint32_t seed_M = 5;
        id<MTLBuffer> x_seed = make_shared(dev, seed_M * bd.D * 2u, keepalive);
        id<MTLBuffer> y_seed = make_shared(dev, seed_M * bd.D * 4u, keepalive);
        fill_half_rows(x_seed, seed_M);

        q4m::GdnState s_base = br.new_gdn_state();
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            br.encode_gdn(enc, gw, s_base, x_seed, y_seed, seed_M);
        });

        const size_t conv_bytes = [(id<MTLBuffer>)s_base.conv length];
        const size_t ssm_bytes  = [(id<MTLBuffer>)s_base.ssm length];
        auto clone_gdn = [&](const q4m::GdnState& src, q4m::GdnState& dst) {
            std::memcpy([(id<MTLBuffer>)dst.conv contents], [(id<MTLBuffer>)src.conv contents], conv_bytes);
            std::memcpy([(id<MTLBuffer>)dst.ssm  contents], [(id<MTLBuffer>)src.ssm  contents], ssm_bytes);
        };

        id<MTLBuffer> x_one = make_shared(dev, bd.D * 2u, keepalive);
        id<MTLBuffer> y_one = make_shared(dev, bd.D * 4u, keepalive);

        for (uint32_t M : {8u, 16u, 24u}) {
            const q4m::VerifyTree tree = make_branching_tree(M);
            id<MTLBuffer> x_tree = make_shared(dev, M * bd.D * 2u, keepalive);
            id<MTLBuffer> y_tree = make_shared(dev, M * bd.D * 4u, keepalive);
            fill_half_rows(x_tree, M);

            q4m::GdnState s_tree = br.new_gdn_state();
            q4m::GdnVerify gv = br.new_gdn_verify();
            clone_gdn(s_base, s_tree);

            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                br.encode_gdn_verify_tree(enc, gw, s_tree, x_tree, y_tree, tree, gv);
            });

            // 1a. Verify zero persistent state pollution during speculative tree verify.
            const double conv_pollute = max_abs_diff_f32(
                static_cast<const float*>([(id<MTLBuffer>)s_tree.conv contents]),
                static_cast<const float*>([(id<MTLBuffer>)s_base.conv contents]), conv_bytes / 4u);
            const double ssm_pollute = max_abs_diff_f32(
                static_cast<const float*>([(id<MTLBuffer>)s_tree.ssm contents]),
                static_cast<const float*>([(id<MTLBuffer>)s_base.ssm contents]), ssm_bytes / 4u);
            check(conv_pollute == 0.0 && ssm_pollute == 0.0,
                  M == 8u ? "gdn_tree_m8_zero_state_pollution" : (M == 16u ? "gdn_tree_m16_zero_state_pollution" : "gdn_tree_m24_zero_state_pollution"),
                  std::max(conv_pollute, ssm_pollute));

            // 1b. Verify EVERY node u matches sequential M=1 along root-to-u path.
            double max_node_err = 0.0;
            const __fp16* xt_ptr = static_cast<const __fp16*>([x_tree contents]);
            const float*  yt_ptr = static_cast<const float*>([y_tree contents]);
            q4m::GdnState s_ref = br.new_gdn_state();
            for (uint32_t u = 0; u < M; ++u) {
                clone_gdn(s_base, s_ref);
                for (uint32_t d = 0; d <= tree.depth[u]; ++d) {
                    const uint32_t anc = tree.anc_at_depth[u * 32u + d];
                    std::memcpy([x_one contents], xt_ptr + static_cast<size_t>(anc) * bd.D, bd.D * 2u);
                    run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                        br.encode_gdn(enc, gw, s_ref, x_one, y_one, 1u);
                    });
                }
                const double err = max_abs_diff_f32(yt_ptr + static_cast<size_t>(u) * bd.D,
                                                    static_cast<const float*>([y_one contents]), bd.D);
                max_node_err = std::max(max_node_err, err);
            }
            check(max_node_err < 2e-3,
                  M == 8u ? "gdn_tree_m8_all_nodes_vs_seq_m1" : (M == 16u ? "gdn_tree_m16_all_nodes_vs_seq_m1" : "gdn_tree_m24_all_nodes_vs_seq_m1"),
                  max_node_err);

            // 1c. Standalone non-linear path commit P = [0, 2, 6] (M=8) or [0, 2, 6, 11] (M>=16) + follow-up M=1 decode.
            q4m::VerifyCommitPath P{};
            P.keep = (M == 8u) ? 3u : 4u;
            P.is_linear = false;
            P.path[0] = 0; P.path[1] = 2; P.path[2] = 6; P.path[3] = 11;

            id<MTLBuffer> x_next = make_shared(dev, bd.D * 2u, keepalive);
            id<MTLBuffer> y_next_tree = make_shared(dev, bd.D * 4u, keepalive);
            id<MTLBuffer> y_next_ref  = make_shared(dev, bd.D * 4u, keepalive);
            fill_half_rows(x_next, 1u);

            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                br.encode_gdn_commit_path(enc, s_tree, gv, P);
                if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                br.encode_gdn(enc, gw, s_tree, x_next, y_next_tree, 1u);
            });

            // Oracle: sequential M=1 along P + [x_next].
            clone_gdn(s_base, s_ref);
            for (uint32_t k = 0; k < P.keep; ++k) {
                std::memcpy([x_one contents], xt_ptr + static_cast<size_t>(P.path[k]) * bd.D, bd.D * 2u);
                run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                    br.encode_gdn(enc, gw, s_ref, x_one, y_one, 1u);
                });
            }
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                br.encode_gdn(enc, gw, s_ref, x_next, y_next_ref, 1u);
            });

            const double next_y_err = max_abs_diff_f32(static_cast<const float*>([y_next_tree contents]),
                                                       static_cast<const float*>([y_next_ref contents]), bd.D);
            const double next_conv_err = max_abs_diff_f32(static_cast<const float*>([(id<MTLBuffer>)s_tree.conv contents]),
                                                          static_cast<const float*>([(id<MTLBuffer>)s_ref.conv contents]), conv_bytes / 4u);
            const double next_ssm_err = max_abs_diff_f32(static_cast<const float*>([(id<MTLBuffer>)s_tree.ssm contents]),
                                                         static_cast<const float*>([(id<MTLBuffer>)s_ref.ssm contents]), ssm_bytes / 4u);
            check(next_y_err < 2e-3 && next_conv_err < 1e-3 && next_ssm_err < 2e-3,
                  M == 8u ? "gdn_tree_m8_standalone_commit_path_rollback" : (M == 16u ? "gdn_tree_m16_standalone_commit_path_rollback" : "gdn_tree_m24_standalone_commit_path_rollback"),
                  std::max({next_y_err, next_conv_err, next_ssm_err}));

            // 1d. Fused deferred commit on next round's encode_gdn_verify_tree(..., &P) for BOTH M=8 (m8_f32) and M=16 (m16)!
            if (M == 8u || M == 16u) {
                q4m::GdnState s_fused = br.new_gdn_state();
                q4m::GdnVerify gv_fused = br.new_gdn_verify();
                clone_gdn(s_base, s_fused);

                // Round 1: tree verify (records into gv_fused)
                run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                    br.encode_gdn_verify_tree(enc, gw, s_fused, x_tree, y_tree, tree, gv_fused);
                });

                // Round 2: another branching tree, fusing deferred commit of P!
                const q4m::VerifyTree tree2 = make_branching_tree(M);
                id<MTLBuffer> x_tree2 = make_shared(dev, M * bd.D * 2u, keepalive);
                id<MTLBuffer> y_tree2 = make_shared(dev, M * bd.D * 4u, keepalive);
                fill_half_rows(x_tree2, M);

                run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                    br.encode_gdn_verify_tree(enc, gw, s_fused, x_tree2, y_tree2, tree2, gv_fused, nil, nil, &P);
                });

                // Reference: advance s_after_P along P, then verify every node of tree2 sequentially.
                q4m::GdnState s_after_P = br.new_gdn_state();
                clone_gdn(s_base, s_after_P);
                for (uint32_t k = 0; k < P.keep; ++k) {
                    std::memcpy([x_one contents], xt_ptr + static_cast<size_t>(P.path[k]) * bd.D, bd.D * 2u);
                    run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                        br.encode_gdn(enc, gw, s_after_P, x_one, y_one, 1u);
                    });
                }
                const double fused_state_err = std::max(
                    max_abs_diff_f32(static_cast<const float*>([(id<MTLBuffer>)s_fused.conv contents]),
                                     static_cast<const float*>([(id<MTLBuffer>)s_after_P.conv contents]), conv_bytes / 4u),
                    max_abs_diff_f32(static_cast<const float*>([(id<MTLBuffer>)s_fused.ssm contents]),
                                     static_cast<const float*>([(id<MTLBuffer>)s_after_P.ssm contents]), ssm_bytes / 4u));

                double max_r2_err = 0.0;
                const __fp16* xt2_ptr = static_cast<const __fp16*>([x_tree2 contents]);
                const float*  yt2_ptr = static_cast<const float*>([y_tree2 contents]);
                for (uint32_t u = 0; u < M; ++u) {
                    clone_gdn(s_after_P, s_ref);
                    for (uint32_t d = 0; d <= tree2.depth[u]; ++d) {
                        const uint32_t anc = tree2.anc_at_depth[u * 32u + d];
                        std::memcpy([x_one contents], xt2_ptr + static_cast<size_t>(anc) * bd.D, bd.D * 2u);
                        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                            br.encode_gdn(enc, gw, s_ref, x_one, y_one, 1u);
                        });
                    }
                    const double err = max_abs_diff_f32(yt2_ptr + static_cast<size_t>(u) * bd.D,
                                                        static_cast<const float*>([y_one contents]), bd.D);
                    max_r2_err = std::max(max_r2_err, err);
                }
                check(fused_state_err < 2e-3 && max_r2_err < 2e-3,
                      M == 8u ? "gdn_tree_m8_fused_deferred_commit_next_round" : "gdn_tree_m16_fused_deferred_commit_next_round",
                      std::max(fused_state_err, max_r2_err));
            }
        }
    }

    // =========================================================================
    // TEST 2: Tree Attention — BOTH Dense (base_pos=6) AND Sparse QSA (base_pos=24)
    // =========================================================================
    for (uint32_t base_pos : {6u, 24u}) {
        const bool is_sparse = (base_pos >= bd.qsa_dims.compress * (bd.qsa_dims.topk + 1u));
        const uint32_t M = 16u;
        const q4m::VerifyTree tree = make_branching_tree(M);

        id<MTLBuffer> x_pre  = make_shared(dev, base_pos * bd.D * 2u, keepalive);
        id<MTLBuffer> y_pre  = make_shared(dev, base_pos * bd.D * 4u, keepalive);
        id<MTLBuffer> x_tree = make_shared(dev, M * bd.D * 2u, keepalive);
        id<MTLBuffer> y_tree = make_shared(dev, M * bd.D * 4u, keepalive);
        id<MTLBuffer> x_one  = make_shared(dev, bd.D * 2u, keepalive);
        id<MTLBuffer> y_one  = make_shared(dev, bd.D * 4u, keepalive);
        fill_half_rows(x_pre, base_pos);
        fill_half_rows(x_tree, M);

        q4m::KvCache kv_base = br.new_kv_cache(bd.kv_capacity);
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            br.encode_attn(enc, aw, kv_base, x_pre, y_pre, base_pos, 0u);
        });

        const size_t k_bytes = [(id<MTLBuffer>)kv_base.k length];
        const size_t v_bytes = [(id<MTLBuffer>)kv_base.v length];
        const size_t r_bytes = [(id<MTLBuffer>)kv_base.idx.ring length];
        const size_t b_bytes = [(id<MTLBuffer>)kv_base.idx.bkeys length];
        auto clone_kv = [&](const q4m::KvCache& src, q4m::KvCache& dst) {
            std::memcpy([(id<MTLBuffer>)dst.k contents], [(id<MTLBuffer>)src.k contents], k_bytes);
            std::memcpy([(id<MTLBuffer>)dst.v contents], [(id<MTLBuffer>)src.v contents], v_bytes);
            std::memcpy([(id<MTLBuffer>)dst.idx.ring contents], [(id<MTLBuffer>)src.idx.ring contents], r_bytes);
            std::memcpy([(id<MTLBuffer>)dst.idx.bkeys contents], [(id<MTLBuffer>)src.idx.bkeys contents], b_bytes);
        };

        q4m::KvCache kv_tree = br.new_kv_cache(bd.kv_capacity);
        clone_kv(kv_base, kv_tree);

        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            br.encode_attn_tree(enc, aw, kv_tree, x_tree, y_tree, tree, base_pos);
        });

        // 2a. QSA ring & bkeys MUST be bit-exact with kv_base (zero speculative QSA pollution!).
        const bool qsa_clean =
            (std::memcmp([(id<MTLBuffer>)kv_tree.idx.ring contents], [(id<MTLBuffer>)kv_base.idx.ring contents], r_bytes) == 0) &&
            (std::memcmp([(id<MTLBuffer>)kv_tree.idx.bkeys contents], [(id<MTLBuffer>)kv_base.idx.bkeys contents], b_bytes) == 0);
        check(qsa_clean, is_sparse ? "attn_tree_sparse_qsa_zero_qsa_pollution" : "attn_tree_dense_zero_qsa_pollution");

        // 2b. Every node u matches sequential M=1 encode_attn along root-to-u path.
        double max_node_err = 0.0;
        const __fp16* xt_ptr = static_cast<const __fp16*>([x_tree contents]);
        const float*  yt_ptr = static_cast<const float*>([y_tree contents]);
        q4m::KvCache kv_ref = br.new_kv_cache(bd.kv_capacity);
        for (uint32_t u = 0; u < M; ++u) {
            clone_kv(kv_base, kv_ref);
            for (uint32_t d = 0; d <= tree.depth[u]; ++d) {
                const uint32_t anc = tree.anc_at_depth[u * 32u + d];
                std::memcpy([x_one contents], xt_ptr + static_cast<size_t>(anc) * bd.D, bd.D * 2u);
                run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                    br.encode_attn(enc, aw, kv_ref, x_one, y_one, 1u, base_pos + d);
                });
            }
            const double err = max_abs_diff_f32(yt_ptr + static_cast<size_t>(u) * bd.D,
                                                static_cast<const float*>([y_one contents]), bd.D);
            max_node_err = std::max(max_node_err, err);
        }
        check(max_node_err < 5e-3,
              is_sparse ? "attn_tree_sparse_qsa_all_nodes_vs_seq_m1" : "attn_tree_dense_all_nodes_vs_seq_m1",
              max_node_err);

        // 2c. Commit non-linear path P = [0, 2, 6, 11] via encode_kv_compact_path + encode_qsa_commit_path,
        // then run 2 follow-up M=1 decode steps (spanning a QSA block boundary!).
        q4m::VerifyCommitPath P{};
        P.keep = 4;
        P.is_linear = false;
        P.path[0] = 0; P.path[1] = 2; P.path[2] = 6; P.path[3] = 11;

        id<MTLBuffer> x_fu = make_shared(dev, 2u * bd.D * 2u, keepalive);
        id<MTLBuffer> y_fu_tree = make_shared(dev, 2u * bd.D * 4u, keepalive);
        id<MTLBuffer> y_fu_ref  = make_shared(dev, 2u * bd.D * 4u, keepalive);
        fill_half_rows(x_fu, 2u);

        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            br.encode_kv_compact_path(enc, kv_tree, base_pos, P);
            if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            br.encode_qsa_commit_path(enc, aw, kv_tree, base_pos, P);
            if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        });
        const __fp16* xfu_ptr = static_cast<const __fp16*>([x_fu contents]);
        for (uint32_t s = 0; s < 2u; ++s) {
            std::memcpy([x_one contents], xfu_ptr + static_cast<size_t>(s) * bd.D, bd.D * 2u);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                br.encode_attn(enc, aw, kv_tree, x_one, y_one, 1u, base_pos + P.keep + s);
            });
            std::memcpy(static_cast<float*>([y_fu_tree contents]) + static_cast<size_t>(s) * bd.D,
                        [y_one contents], bd.D * 4u);
        }

        // Oracle: sequential M=1 along P + 2 follow-up tokens.
        clone_kv(kv_base, kv_ref);
        for (uint32_t k = 0; k < P.keep; ++k) {
            std::memcpy([x_one contents], xt_ptr + static_cast<size_t>(P.path[k]) * bd.D, bd.D * 2u);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                br.encode_attn(enc, aw, kv_ref, x_one, y_one, 1u, base_pos + k);
            });
        }
        for (uint32_t s = 0; s < 2u; ++s) {
            std::memcpy([x_one contents], xfu_ptr + static_cast<size_t>(s) * bd.D, bd.D * 2u);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                br.encode_attn(enc, aw, kv_ref, x_one, y_one, 1u, base_pos + P.keep + s);
            });
            std::memcpy(static_cast<float*>([y_fu_ref contents]) + static_cast<size_t>(s) * bd.D,
                        [y_one contents], bd.D * 4u);
        }

        const double fu_err = max_abs_diff_f32(static_cast<const float*>([y_fu_tree contents]),
                                               static_cast<const float*>([y_fu_ref contents]), 2u * bd.D);
        // Also compare committed QSA block keys up to (base_pos + P.keep + 2) / compress!
        const uint32_t n_blk = (base_pos + P.keep + 2u) / bd.qsa_dims.compress;
        const double bk_err = max_abs_diff_f32(
            static_cast<const float*>([(id<MTLBuffer>)kv_tree.idx.bkeys contents]),
            static_cast<const float*>([(id<MTLBuffer>)kv_ref.idx.bkeys contents]),
            static_cast<size_t>(n_blk) * bd.qsa_dims.ID);
        check(fu_err < 5e-3 && bk_err < 1e-4,
              is_sparse ? "attn_tree_sparse_qsa_compact_and_commit_path" : "attn_tree_dense_compact_and_commit_path",
              std::max(fu_err, bk_err));
    }
}

void test_ple_conv_tree(mi::MetalContext& ctx) {
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
    std::vector<id<MTLBuffer>> keepalive;
    std::mt19937 rng(991234);

    id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_ops_m30.metallib");
    if (lib == nil) throw std::runtime_error("tfc_ops_m30.metallib unavailable");

    constexpr uint32_t D = 64;
    constexpr uint32_t TAPS = 4;
    constexpr uint32_t DIL = 3;
    constexpr uint32_t NS = (TAPS - 1u) * DIL; // 9
    constexpr uint32_t M = 16;

    id<MTLComputePipelineState> p_lin = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        dev, "tfc_ops", lib, "tfc_ple_conv", {{mi::fc::FC_DIM_D, D}, {mi::fc::FC_CONV_WIDTH, TAPS}}, {});
    id<MTLComputePipelineState> p_tree = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        dev, "tfc_ops", lib, "tfc_ple_conv_tree", {{mi::fc::FC_DIM_D, D}, {mi::fc::FC_CONV_WIDTH, TAPS}}, {});
    id<MTLComputePipelineState> p_commit = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        dev, "tfc_ops", lib, "tfc_ple_conv_commit_path", {{mi::fc::FC_DIM_D, D}, {mi::fc::FC_CONV_WIDTH, TAPS}}, {});

    const q4m::VerifyTree tree = make_branching_tree(M);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    id<MTLBuffer> b_nc   = make_shared(dev, M * D * 4u, keepalive);
    id<MTLBuffer> b_v    = make_shared(dev, M * D * 4u, keepalive);
    id<MTLBuffer> b_sig  = make_shared(dev, M * D * 4u, keepalive);
    id<MTLBuffer> b_cw   = make_shared(dev, TAPS * D * 4u, keepalive);
    id<MTLBuffer> b_st0  = make_shared(dev, NS * D * 4u, keepalive);
    id<MTLBuffer> b_out  = make_shared(dev, M * D * 2u, keepalive);
    id<MTLBuffer> b_st_c = make_shared(dev, NS * D * 4u, keepalive);

    auto fill_f32 = [&](id<MTLBuffer> b, size_t n) {
        float* p = static_cast<float*>([b contents]);
        for (size_t i = 0; i < n; ++i) p[i] = nd(rng);
    };
    fill_f32(b_nc, M * D);
    fill_f32(b_v, M * D);
    fill_f32(b_sig, M * D);
    fill_f32(b_cw, TAPS * D);
    fill_f32(b_st0, NS * D);

    struct PleTreeRt {
        uint32_t M, keep, pad0, pad1;
        int32_t  parent[32];
        uint32_t path[32];
    } rt{};
    rt.M = M;
    for (uint32_t i = 0; i < M; ++i) rt.parent[i] = tree.parent[i];

    // Snapshot initial state to verify tfc_ple_conv_tree never mutates ST_IN.
    std::vector<float> st0_copy(NS * D);
    std::memcpy(st0_copy.data(), [b_st0 contents], NS * D * 4u);

    run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_tree];
        bind_buffers(enc, {b_nc, b_v, b_sig, b_cw, b_st0, b_out});
        [enc setBytes:&rt length:sizeof(rt) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(D, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    });

    const double st_pollute = max_abs_diff_f32(st0_copy.data(), static_cast<const float*>([b_st0 contents]), NS * D);
    check(st_pollute == 0.0, "ple_conv_tree_zero_state_pollution", st_pollute);

    // Compare every node u against sequential M=1 tfc_ple_conv along root-to-u path.
    id<MTLBuffer> b_nc1  = make_shared(dev, D * 4u, keepalive);
    id<MTLBuffer> b_v1   = make_shared(dev, D * 4u, keepalive);
    id<MTLBuffer> b_sig1 = make_shared(dev, D * 4u, keepalive);
    id<MTLBuffer> b_st_a = make_shared(dev, NS * D * 4u, keepalive);
    id<MTLBuffer> b_st_b = make_shared(dev, NS * D * 4u, keepalive);
    id<MTLBuffer> b_out1 = make_shared(dev, D * 2u, keepalive);

    double max_node_err = 0.0;
    const float* nc_all  = static_cast<const float*>([b_nc contents]);
    const float* v_all   = static_cast<const float*>([b_v contents]);
    const float* sig_all = static_cast<const float*>([b_sig contents]);
    const __fp16* out_all = static_cast<const __fp16*>([b_out contents]);

    for (uint32_t u = 0; u < M; ++u) {
        std::memcpy([b_st_a contents], st0_copy.data(), NS * D * 4u);
        id<MTLBuffer> cur_in = b_st_a, cur_out = b_st_b;
        const uint32_t one = 1u;
        for (uint32_t d = 0; d <= tree.depth[u]; ++d) {
            const uint32_t anc = tree.anc_at_depth[u * 32u + d];
            std::memcpy([b_nc1 contents], nc_all + anc * D, D * 4u);
            std::memcpy([b_v1 contents], v_all + anc * D, D * 4u);
            std::memcpy([b_sig1 contents], sig_all + anc * D, D * 4u);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p_lin];
                bind_buffers(enc, {b_nc1, b_v1, b_sig1, b_cw, cur_in, b_out1, cur_out});
                [enc setBytes:&one length:sizeof(one) atIndex:7];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            });
            std::swap(cur_in, cur_out);
        }
        const __fp16* ref_h = static_cast<const __fp16*>([b_out1 contents]);
        for (uint32_t c = 0; c < D; ++c) {
            const double diff = std::fabs(double(out_all[u * D + c]) - double(ref_h[c]));
            max_node_err = std::max(max_node_err, diff);
        }
    }
    check(max_node_err < 1e-4, "ple_conv_tree_all_nodes_vs_seq_m1", max_node_err);

    // Non-linear path commit P = [0, 2, 6, 11, 14] (keep=5) -> check ST_OUT parity vs sequential M=1 along P.
    rt.keep = 5;
    rt.path[0] = 0; rt.path[1] = 2; rt.path[2] = 6; rt.path[3] = 11; rt.path[4] = 14;
    run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_commit];
        bind_buffers(enc, {b_nc, b_st0, b_st_c});
        [enc setBytes:&rt length:sizeof(rt) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D, NS, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    });

    std::memcpy([b_st_a contents], st0_copy.data(), NS * D * 4u);
    id<MTLBuffer> cur_in = b_st_a, cur_out = b_st_b;
    const uint32_t one = 1u;
    for (uint32_t k = 0; k < rt.keep; ++k) {
        const uint32_t anc = rt.path[k];
        std::memcpy([b_nc1 contents], nc_all + anc * D, D * 4u);
        std::memcpy([b_v1 contents], v_all + anc * D, D * 4u);
        std::memcpy([b_sig1 contents], sig_all + anc * D, D * 4u);
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_lin];
            bind_buffers(enc, {b_nc1, b_v1, b_sig1, b_cw, cur_in, b_out1, cur_out});
            [enc setBytes:&one length:sizeof(one) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        });
        std::swap(cur_in, cur_out);
    }
    const double st_commit_err = max_abs_diff_f32(
        static_cast<const float*>([b_st_c contents]),
        static_cast<const float*>([cur_in contents]), NS * D);
    check(st_commit_err < 1e-6, "ple_conv_tree_commit_path_state_parity", st_commit_err);
}

// =========================================================================
// TEST 4: Paged Q8 KV + Sparse QSA Cross-Page-Boundary Tree Verify & Deferred Commit
//   Verifies:
//     - Tree at base_pos=30 (straddling 32-token page 0 [0..31] and page 1 [32..45], sparse QSA active).
//     - Non-linear accepted path P=[0, 2, 6, 11] where node 2 sits at slot 32 (page 1) and compacts into
//       slot 31 (page 0), crossing the 32-token page boundary backwards!
//     - Deferred commit_tokens ordering: pages remain unsealed & unshrunk across next-round prepare_kv_write
//       until encode_kv_compact_path_paged + encode_qsa_commit_path_paged finish on GPU, after which page 0
//       seals & radix-indexes cleanly with exact compacted KV & bk_slab.
// =========================================================================
void test_paged_kv_cross_page_tree_commit(mi::MetalContext& ctx) {
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
    std::vector<id<MTLBuffer>> keepalive;
    std::mt19937 rng(202699);

    q4m::BranchDims bd{};
    bd.D = 256;
    bd.Hk = 2;
    bd.Hv = 8;
    bd.Dk = 128;
    bd.Dv = 128;
    bd.conv_kernel = 4;
    bd.Hq = 4;
    bd.Hkv = 2;
    bd.Dh = 256;
    bd.rotary_dim = 64;
    bd.rope_theta = 1e6f;
    bd.eps = 1e-6f;
    bd.gate_sigmoid = true;
    bd.max_rows = 64;
    bd.kv_capacity = 256;
    bd.hc = 4;
    bd.kv_bits = 8;        // Q8_G64 paged KV (production Qwen4 default)
    bd.paged_kv = true;
    bd.bkeys_f16 = false;
    bd.qsa = true;
    bd.q4_group_size = 64;
    bd.qsa_dims.D = bd.D;
    bd.qsa_dims.IH = 4;
    bd.qsa_dims.ID = 128;
    bd.qsa_dims.compress = 4;
    bd.qsa_dims.topk = 4;  // sparse QSA triggers at pos >= 20!
    bd.qsa_dims.Hq = bd.Hq;
    bd.qsa_dims.Hkv = bd.Hkv;
    bd.qsa_dims.Dh = bd.Dh;
    bd.qsa_dims.rotary_dim = bd.rotary_dim;
    bd.qsa_dims.rope_theta = bd.rope_theta;
    bd.qsa_dims.eps = bd.eps;
    bd.qsa_dims.max_rows = bd.max_rows;
    bd.qsa_dims.kv_bits = bd.kv_bits;
    bd.qsa_dims.paged = true;
    bd.qsa_dims.bkeys_f16 = bd.bkeys_f16;

    const float sc = 0.02f;
    q4m::AttnWeights aw{};
    aw.q = make_rand_q4(dev, 2u * bd.Hq * bd.Dh, bd.D, bd.q4_group_size, rng, sc, keepalive);
    aw.k = make_rand_q4(dev, bd.Hkv * bd.Dh, bd.D, bd.q4_group_size, rng, sc, keepalive);
    aw.v = make_rand_q4(dev, bd.Hkv * bd.Dh, bd.D, bd.q4_group_size, rng, sc, keepalive);
    aw.o = make_rand_q4(dev, bd.D, bd.Hq * bd.Dh, bd.q4_group_size, rng, sc, keepalive);
    aw.idx.proj = make_rand_q4(dev, (bd.qsa_dims.IH + 1u) * bd.qsa_dims.ID, bd.D, bd.q4_group_size, rng, sc, keepalive);
    {
        aw.idx.proj_k = aw.idx.proj;
        const size_t lo = static_cast<size_t>(bd.qsa_dims.IH) * bd.qsa_dims.ID;
        const size_t wrow = bd.D / 2u, srow = (bd.D / bd.q4_group_size) * 2u;
        aw.idx.proj_k.w.offset += lo * wrow;
        aw.idx.proj_k.w.nbytes = static_cast<size_t>(bd.qsa_dims.ID) * wrow;
        aw.idx.proj_k.s.offset += lo * srow;
        aw.idx.proj_k.s.nbytes = static_cast<size_t>(bd.qsa_dims.ID) * srow;
        aw.idx.proj_k.b.offset += lo * srow;
        aw.idx.proj_k.b.nbytes = static_cast<size_t>(bd.qsa_dims.ID) * srow;
        aw.idx.proj_k.out = bd.qsa_dims.ID;

        std::vector<float> qn(bd.Dh, 1.0f), kn(bd.Dh, 1.0f), iqn(bd.qsa_dims.ID, 1.0f), ikn(bd.qsa_dims.ID, 1.0f);
        aw.q_norm = make_bf16_vec(dev, qn, keepalive);
        aw.k_norm = make_bf16_vec(dev, kn, keepalive);
        aw.idx.q_ln = make_bf16_vec(dev, iqn, keepalive);
        aw.idx.k_ln = make_bf16_vec(dev, ikn, keepalive);
    }

    std::vector<const q4m::Q4W*> linears = {&aw.q, &aw.k, &aw.v, &aw.o, &aw.idx.proj, &aw.idx.proj_k};
    q4m::Branches br;
    br.init(dev, bd, linears, nullptr, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs(), &ctx);

    constexpr uint32_t kSlabPages = 16u;
    const size_t slab_kv_sz = static_cast<size_t>(kSlabPages) * mi::RadixKvPool::PAGE_TOK * bd.Hkv * bd.Dh; // 8-bit = 1 byte/elem
    const size_t slab_sb_sz = static_cast<size_t>(kSlabPages) * mi::RadixKvPool::PAGE_TOK * bd.Hkv * (bd.Dh / 64u) * 2u * sizeof(uint16_t);
    const size_t slab_bk_sz = static_cast<size_t>(kSlabPages) * (mi::RadixKvPool::PAGE_TOK / bd.qsa_dims.compress) * bd.qsa_dims.ID * sizeof(float);

    auto init_paged_kv = [&](q4m::KvCache& c) {
        c = br.new_kv_cache(bd.kv_capacity);
        c.k_slabs[0]  = make_shared(dev, slab_kv_sz, keepalive);
        c.v_slabs[0]  = make_shared(dev, slab_kv_sz, keepalive);
        c.ks_slabs[0] = make_shared(dev, slab_sb_sz, keepalive);
        c.vs_slabs[0] = make_shared(dev, slab_sb_sz, keepalive);
        c.bk_slabs[0] = make_shared(dev, slab_bk_sz, keepalive);
        c.slab_table.k_slab[0]  = [(id<MTLBuffer>)c.k_slabs[0] gpuAddress];
        c.slab_table.v_slab[0]  = [(id<MTLBuffer>)c.v_slabs[0] gpuAddress];
        c.slab_table.ks_slab[0] = [(id<MTLBuffer>)c.ks_slabs[0] gpuAddress];
        c.slab_table.vs_slab[0] = [(id<MTLBuffer>)c.vs_slabs[0] gpuAddress];
        c.slab_table.bk_slab[0] = [(id<MTLBuffer>)c.bk_slabs[0] gpuAddress];
        std::memcpy([(id<MTLBuffer>)c.buf_slab_table contents], &c.slab_table, sizeof(q4m::Q4KvSlabTableHost));
        if (ctx.supports_residency_set()) {
            ctx.add_resident_allocations({c.k_slabs[0], c.v_slabs[0], c.ks_slabs[0], c.vs_slabs[0], c.bk_slabs[0]},
                                         /*commit_now=*/true);
        }
    };
    auto use_slabs = [&](id<MTLComputeCommandEncoder> enc, const q4m::KvCache& c) {
        if (ctx.supports_residency_set()) return;
        __unsafe_unretained id<MTLResource> res[5] = {
            (id<MTLBuffer>)c.k_slabs[0], (id<MTLBuffer>)c.v_slabs[0],
            (id<MTLBuffer>)c.ks_slabs[0], (id<MTLBuffer>)c.vs_slabs[0], (id<MTLBuffer>)c.bk_slabs[0]
        };
        [enc useResources:res count:5 usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
    };

    q4m::KvCache kv_tree{}, kv_ref{};
    init_paged_kv(kv_tree);
    init_paged_kv(kv_ref);

    mi::RadixKvPool pool_tree, pool_ref;
    pool_tree.register_slab(0u, kSlabPages);
    pool_ref.register_slab(0u, kSlabPages);
    std::vector<uint32_t> pages_tree, pages_ref;
    id<MTLBuffer> pt_tree = make_shared(dev, 64u * sizeof(uint32_t), keepalive);
    id<MTLBuffer> pt_ref  = make_shared(dev, 64u * sizeof(uint32_t), keepalive);
    auto sync_pt = [](const mi::RadixKvPool& pool, const std::vector<uint32_t>& pages, id<MTLBuffer> pt_buf) {
        uint32_t* pt = static_cast<uint32_t*>([pt_buf contents]);
        for (size_t i = 0; i < pages.size(); ++i) pt[i] = pool.packed_id(pages[i]);
    };
    auto no_alloc = [](uint32_t, uint32_t) { return false; };

    constexpr uint32_t base_pos = 30u; // 2 tokens before the 32-token page boundary!
    constexpr uint32_t M = 16u;
    const q4m::VerifyTree tree = make_branching_tree(M);

    std::normal_distribution<float> xdist(0.0f, 0.5f);
    auto fill_half_rows = [&](id<MTLBuffer> b, uint32_t rows) {
        __fp16* p = static_cast<__fp16*>([b contents]);
        for (size_t i = 0; i < static_cast<size_t>(rows) * bd.D; ++i) p[i] = static_cast<__fp16>(xdist(rng));
    };
    id<MTLBuffer> x_pre  = make_shared(dev, base_pos * bd.D * 2u, keepalive);
    id<MTLBuffer> y_pre  = make_shared(dev, base_pos * bd.D * 4u, keepalive);
    id<MTLBuffer> x_tree = make_shared(dev, M * bd.D * 2u, keepalive);
    id<MTLBuffer> y_tree = make_shared(dev, M * bd.D * 4u, keepalive);
    id<MTLBuffer> x_fu   = make_shared(dev, 2u * bd.D * 2u, keepalive);
    id<MTLBuffer> y_fu_t = make_shared(dev, 2u * bd.D * 4u, keepalive);
    id<MTLBuffer> y_fu_r = make_shared(dev, 2u * bd.D * 4u, keepalive);
    id<MTLBuffer> x_one  = make_shared(dev, bd.D * 2u, keepalive);
    id<MTLBuffer> y_one  = make_shared(dev, bd.D * 4u, keepalive);
    fill_half_rows(x_pre, base_pos);
    fill_half_rows(x_tree, M);
    fill_half_rows(x_fu, 2u);

    std::vector<int> pre_toks(base_pos);
    for (uint32_t i = 0; i < base_pos; ++i) pre_toks[i] = 100 + static_cast<int>(i);

    std::vector<mi::RadixKvPool::CowCopyOp> cows;
    pool_tree.ensure_writable_range(pages_tree, 0, base_pos, cows, no_alloc);
    pool_ref.ensure_writable_range(pages_ref, 0, base_pos, cows, no_alloc);
    sync_pt(pool_tree, pages_tree, pt_tree);
    sync_pt(pool_ref, pages_ref, pt_ref);

    // Prefill 30 tokens into both paged caches.
    run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
        use_slabs(enc, kv_tree);
        br.encode_attn(enc, aw, kv_tree, x_pre, y_pre, base_pos, 0u, nil, nil, pt_tree);
    });
    run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
        use_slabs(enc, kv_ref);
        br.encode_attn(enc, aw, kv_ref, x_pre, y_pre, base_pos, 0u, nil, nil, pt_ref);
    });
    pool_tree.commit_tokens(pages_tree, 0, pre_toks.data(), base_pos);
    pool_ref.commit_tokens(pages_ref, 0, pre_toks.data(), base_pos);

    // Allocate speculative pages for tree verify [30..45] (page 0 + page 1).
    pool_tree.ensure_writable_range(pages_tree, base_pos, M, cows, no_alloc);
    sync_pt(pool_tree, pages_tree, pt_tree);
    check(pages_tree.size() == 2u && !pool_tree.page(pages_tree[0]).sealed, "paged_tree_alloc_straddles_page_boundary");

    // Run paged sparse QSA tree verify!
    run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
        use_slabs(enc, kv_tree);
        br.encode_attn_tree(enc, aw, kv_tree, x_tree, y_tree, tree, base_pos, nil, nil, pt_tree);
    });

    // Accept non-linear path P = [0, 2, 6, 11] (keep = 4):
    //   P[0]=0 -> pos 30 (page 0) -> slot 30 (page 0)
    //   P[1]=2 -> pos 32 (page 1!) -> slot 31 (page 0!)  <-- crosses page boundary backwards!
    //   P[2]=6 -> pos 36 (page 1) -> slot 32 (page 1)
    //   P[3]=11 -> pos 41 (page 1) -> slot 33 (page 1)
    q4m::VerifyCommitPath P{};
    P.keep = 4;
    P.is_linear = false;
    P.path[0] = 0; P.path[1] = 2; P.path[2] = 6; P.path[3] = 11;
    const int acc_toks[4] = {500, 502, 506, 511};

    // Simulate the EXACT deferred next-round flow:
    //   1) Do NOT call commit_tokens yet; next round prepares range [34..41] (pages remain unshrunk & unsealed!).
    //   2) Single CB runs encode_kv_compact_path_paged + encode_qsa_commit_path_paged, barrier, then next-round decode!
    //   3) After GPU completes, call commit_tokens(..., truncate_tail=false) -> page 0 seals & radix-indexes cleanly!
    pool_tree.ensure_writable_range(pages_tree, base_pos + P.keep, 8, cows, no_alloc);
    sync_pt(pool_tree, pages_tree, pt_tree);
    check(pages_tree.size() == 2u && !pool_tree.page(pages_tree[0]).sealed && !pool_tree.page(pages_tree[1]).sealed,
          "paged_tree_deferred_pages_unsealed_before_gpu_commit");

    const __fp16* xfu_ptr = static_cast<const __fp16*>([x_fu contents]);
    std::memcpy([x_one contents], xfu_ptr, bd.D * 2u);
    run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
        use_slabs(enc, kv_tree);
        br.encode_kv_compact_path(enc, kv_tree, base_pos, P, pt_tree);
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        br.encode_qsa_commit_path(enc, aw, kv_tree, base_pos, P, pt_tree);
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        br.encode_attn(enc, aw, kv_tree, x_one, y_one, 1u, base_pos + P.keep, nil, nil, pt_tree);
    });
    std::memcpy([y_fu_t contents], [y_one contents], bd.D * 4u);

    // Post-GPU deferred radix commit (exact mirror of run_chunk in qwen4_forward.mm!).
    pool_tree.commit_tokens(pages_tree, base_pos, acc_toks, static_cast<int>(P.keep), 0, 0, /*truncate_tail=*/false);
    check(pool_tree.page(pages_tree[0]).sealed && pool_tree.page(pages_tree[0]).radix_indexed &&
          !pool_tree.page(pages_tree[1]).sealed && pool_tree.radix_indexed_pages() == 1u,
          "paged_tree_post_gpu_commit_seals_page0_radix");

    // Second follow-up token at pos 35 (page 1).
    const int fu_toks[2] = {600, 601};
    pool_tree.commit_tokens(pages_tree, base_pos + P.keep, &fu_toks[0], 1, 0, 0);
    std::memcpy([x_one contents], xfu_ptr + bd.D, bd.D * 2u);
    run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
        use_slabs(enc, kv_tree);
        br.encode_attn(enc, aw, kv_tree, x_one, y_one, 1u, base_pos + P.keep + 1u, nil, nil, pt_tree);
    });
    std::memcpy(static_cast<float*>([y_fu_t contents]) + bd.D, [y_one contents], bd.D * 4u);
    pool_tree.commit_tokens(pages_tree, base_pos + P.keep + 1, &fu_toks[1], 1, 0, 0);

    // Oracle: sequential M=1 paged Q8 encode_attn along P + [fu0, fu1].
    const __fp16* xt_ptr = static_cast<const __fp16*>([x_tree contents]);
    pool_ref.ensure_writable_range(pages_ref, base_pos, P.keep + 2u, cows, no_alloc);
    sync_pt(pool_ref, pages_ref, pt_ref);
    for (uint32_t k = 0; k < P.keep; ++k) {
        std::memcpy([x_one contents], xt_ptr + static_cast<size_t>(P.path[k]) * bd.D, bd.D * 2u);
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            use_slabs(enc, kv_ref);
            br.encode_attn(enc, aw, kv_ref, x_one, y_one, 1u, base_pos + k, nil, nil, pt_ref);
        });
    }
    for (uint32_t s = 0; s < 2u; ++s) {
        std::memcpy([x_one contents], xfu_ptr + static_cast<size_t>(s) * bd.D, bd.D * 2u);
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            use_slabs(enc, kv_ref);
            br.encode_attn(enc, aw, kv_ref, x_one, y_one, 1u, base_pos + P.keep + s, nil, nil, pt_ref);
        });
        std::memcpy(static_cast<float*>([y_fu_r contents]) + static_cast<size_t>(s) * bd.D, [y_one contents], bd.D * 4u);
    }

    const double fu_err = max_abs_diff_f32(static_cast<const float*>([y_fu_t contents]),
                                           static_cast<const float*>([y_fu_r contents]), 2u * bd.D);
    // Also verify QSA paged bk_slab parity on BOTH page 0 (blocks 0..7) and page 1 (block 8)!
    const uint32_t p0_t = mi::RadixKvPool::unpack_page_in_slab(pool_tree.packed_id(pages_tree[0]));
    const uint32_t p1_t = mi::RadixKvPool::unpack_page_in_slab(pool_tree.packed_id(pages_tree[1]));
    const uint32_t p0_r = mi::RadixKvPool::unpack_page_in_slab(pool_ref.packed_id(pages_ref[0]));
    const uint32_t p1_r = mi::RadixKvPool::unpack_page_in_slab(pool_ref.packed_id(pages_ref[1]));
    const float* bkt = static_cast<const float*>([(id<MTLBuffer>)kv_tree.bk_slabs[0] contents]);
    const float* bkr = static_cast<const float*>([(id<MTLBuffer>)kv_ref.bk_slabs[0] contents]);
    const double bk_p0_err = max_abs_diff_f32(bkt + static_cast<size_t>(p0_t) * 8u * bd.qsa_dims.ID,
                                              bkr + static_cast<size_t>(p0_r) * 8u * bd.qsa_dims.ID, 8u * bd.qsa_dims.ID);
    const double bk_p1_err = max_abs_diff_f32(bkt + static_cast<size_t>(p1_t) * 8u * bd.qsa_dims.ID,
                                              bkr + static_cast<size_t>(p1_r) * 8u * bd.qsa_dims.ID, 1u * bd.qsa_dims.ID);
    check(fu_err < 1.5e-2 && bk_p0_err < 1e-4 && bk_p1_err < 1e-4,
          "paged_tree_cross_page_compact_qsa_commit_and_followup_parity",
          std::max({fu_err, bk_p0_err, bk_p1_err}));

    // Verify radix prefix lookup hits the sealed page 0 with exact compacted tokens [0..29, 500, 502]!
    std::vector<int> full_query = pre_toks;
    full_query.push_back(acc_toks[0]);
    full_query.push_back(acc_toks[1]);
    full_query.push_back(acc_toks[2]);
    std::vector<uint32_t> matched;
    const size_t n_hit = pool_tree.match_radix_prefix(full_query.data(), full_query.size(), matched);
    check(n_hit == 1u && matched.size() == 1u && matched[0] == pages_tree[0],
          "paged_tree_radix_prefix_matches_sealed_compacted_page0");

    // -------------------------------------------------------------------------
    // TEST 4b: Shrinking next-round case (need_pages < orig_pages):
    //   base_pos=29, M=16 ([29..44], 2 pages), accepted path P=[0, 5] (keep=2, pos=31,
    //   where P[1]=5 sits at slot 34 on page 1 and compacts into slot 30 on page 0),
    //   followed by next_M=1 at pos=31 (which alone only needs 1 page [0..31]!).
    //   Mirrors prepare_kv_write's eff_n pinning of max_src until post-GPU truncate_seq(32).
    // -------------------------------------------------------------------------
    {
        q4m::KvCache kv_s{}, kv_sref{};
        init_paged_kv(kv_s);
        init_paged_kv(kv_sref);

        mi::RadixKvPool pool_s, pool_sref;
        pool_s.register_slab(0u, kSlabPages);
        pool_sref.register_slab(0u, kSlabPages);
        std::vector<uint32_t> pages_s, pages_sref;
        id<MTLBuffer> pt_s    = make_shared(dev, 64u * sizeof(uint32_t), keepalive);
        id<MTLBuffer> pt_sref = make_shared(dev, 64u * sizeof(uint32_t), keepalive);

        constexpr uint32_t bp = 29u;
        std::vector<int> pre29(bp);
        for (uint32_t i = 0; i < bp; ++i) pre29[i] = 200 + static_cast<int>(i);

        pool_s.ensure_writable_range(pages_s, 0, bp, cows, no_alloc);
        pool_sref.ensure_writable_range(pages_sref, 0, bp, cows, no_alloc);
        sync_pt(pool_s, pages_s, pt_s);
        sync_pt(pool_sref, pages_sref, pt_sref);

        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            use_slabs(enc, kv_s);
            br.encode_attn(enc, aw, kv_s, x_pre, y_pre, bp, 0u, nil, nil, pt_s);
        });
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            use_slabs(enc, kv_sref);
            br.encode_attn(enc, aw, kv_sref, x_pre, y_pre, bp, 0u, nil, nil, pt_sref);
        });
        pool_s.commit_tokens(pages_s, 0, pre29.data(), bp);
        pool_sref.commit_tokens(pages_sref, 0, pre29.data(), bp);

        // Tree verify [29..44] allocates page 1.
        pool_s.ensure_writable_range(pages_s, bp, M, cows, no_alloc);
        sync_pt(pool_s, pages_s, pt_s);
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            use_slabs(enc, kv_s);
            br.encode_attn_tree(enc, aw, kv_s, x_tree, y_tree, tree, bp, nil, nil, pt_s);
        });

        // Accept P = [0, 5] (keep=2 -> pos=31); slot 29+5=34 sits on page 1!
        q4m::VerifyCommitPath Ps{};
        Ps.keep = 2;
        Ps.is_linear = false;
        Ps.path[0] = 0; Ps.path[1] = 5;
        const int acc2[2] = {700, 705};
        const int next_tok = 799;
        const uint32_t p1_slot = pages_s[1];

        // Next round: pos=31, next_M=1 -> eff_n pins through bp + max_src + 1 = 35 so page 1 is NOT popped!
        const int next_pos = static_cast<int>(bp + Ps.keep); // 31
        const int next_M = 1;
        uint32_t max_src = 0u;
        for (uint32_t i = 0; i < Ps.keep; ++i) max_src = std::max(max_src, Ps.path[i]);
        const int eff_n = std::max(next_M, static_cast<int>(bp + max_src + 1u) - next_pos);
        pool_s.ensure_writable_range(pages_s, next_pos, eff_n, cows, no_alloc);
        sync_pt(pool_s, pages_s, pt_s);
        check(pages_s.size() == 2u && pool_s.page(p1_slot).refcnt == 1u && !pool_s.page(pages_s[0]).sealed,
              "paged_tree_shrink_next_pins_src_page_before_gpu_commit");

        // Single CB: compact [34]->[30] + QSA commit + next-round decode at pos=31!
        std::memcpy([x_one contents], xfu_ptr, bd.D * 2u);
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            use_slabs(enc, kv_s);
            br.encode_kv_compact_path(enc, kv_s, bp, Ps, pt_s);
            if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            br.encode_qsa_commit_path(enc, aw, kv_s, bp, Ps, pt_s);
            if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            br.encode_attn(enc, aw, kv_s, x_one, y_one, 1u, static_cast<uint32_t>(next_pos), nil, nil, pt_s);
        });
        std::vector<float> y_s_out(bd.D);
        std::memcpy(y_s_out.data(), [y_one contents], bd.D * 4u);

        // Post-GPU: commit deferred tree tokens (truncate_tail=false), truncate to pos+M=32 (frees page 1!),
        // then commit next_tok at pos=31 (seals page 0 at 32 tokens!).
        pool_s.commit_tokens(pages_s, bp, acc2, static_cast<int>(Ps.keep), 0, 0, /*truncate_tail=*/false);
        pool_s.truncate_seq(pages_s, static_cast<size_t>(next_pos + next_M));
        pool_s.commit_tokens(pages_s, next_pos, &next_tok, 1, 0, 0, /*truncate_tail=*/true);
        check(pages_s.size() == 1u && pool_s.page(p1_slot).refcnt == 0u &&
              pool_s.page(pages_s[0]).sealed && pool_s.page(pages_s[0]).radix_indexed,
              "paged_tree_shrink_next_frees_p1_and_seals_p0_post_gpu");

        // Oracle: sequential M=1 along P=[0, 5] + next_tok at pos=31.
        pool_sref.ensure_writable_range(pages_sref, bp, Ps.keep + 1u, cows, no_alloc);
        sync_pt(pool_sref, pages_sref, pt_sref);
        for (uint32_t k = 0; k < Ps.keep; ++k) {
            std::memcpy([x_one contents], xt_ptr + static_cast<size_t>(Ps.path[k]) * bd.D, bd.D * 2u);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                use_slabs(enc, kv_sref);
                br.encode_attn(enc, aw, kv_sref, x_one, y_one, 1u, bp + k, nil, nil, pt_sref);
            });
        }
        std::memcpy([x_one contents], xfu_ptr, bd.D * 2u);
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            use_slabs(enc, kv_sref);
            br.encode_attn(enc, aw, kv_sref, x_one, y_one, 1u, static_cast<uint32_t>(next_pos), nil, nil, pt_sref);
        });
        const double s_err = max_abs_diff_f32(y_s_out.data(), static_cast<const float*>([y_one contents]), bd.D);
        const uint32_t p0_s  = mi::RadixKvPool::unpack_page_in_slab(pool_s.packed_id(pages_s[0]));
        const uint32_t p0_sr = mi::RadixKvPool::unpack_page_in_slab(pool_sref.packed_id(pages_sref[0]));
        const double s_bk_err = max_abs_diff_f32(
            static_cast<const float*>([(id<MTLBuffer>)kv_s.bk_slabs[0] contents]) + static_cast<size_t>(p0_s) * 8u * bd.qsa_dims.ID,
            static_cast<const float*>([(id<MTLBuffer>)kv_sref.bk_slabs[0] contents]) + static_cast<size_t>(p0_sr) * 8u * bd.qsa_dims.ID,
            8u * bd.qsa_dims.ID);
        check(s_err < 1.5e-2 && s_bk_err < 1e-4,
              "paged_tree_shrink_next_followup_and_bk_slab_parity", std::max(s_err, s_bk_err));
    }
}

// =========================================================================
// MICRO-BENCHMARK (--bench): Real Qwen4-35B-A3B GDN (30L) & QSA (10L) M=1..32
// =========================================================================
void bench_gdn_and_qsa(mi::MetalContext& ctx) {
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
    std::vector<id<MTLBuffer>> keepalive;
    std::mt19937 rng(424242);

    q4m::BranchDims bd{};
    bd.D = 2048;
    bd.Hk = 16;
    bd.Hv = 32;
    bd.Dk = 128;
    bd.Dv = 128;
    bd.conv_kernel = 4;
    bd.Hq = 16;
    bd.Hkv = 2;
    bd.Dh = 256;
    bd.rotary_dim = 64;
    bd.rope_theta = 1e7f;
    bd.eps = 1e-6f;
    bd.gate_sigmoid = true;
    bd.max_rows = 64;
    bd.kv_capacity = 20480;
    bd.hc = 4;
    bd.kv_bits = 8;
    bd.paged_kv = true;
    bd.bkeys_f16 = false;
    bd.qsa = true;
    bd.q4_group_size = 32;
    bd.qsa_dims.D = bd.D;
    bd.qsa_dims.IH = 4;
    bd.qsa_dims.ID = 128;
    bd.qsa_dims.compress = 4;
    bd.qsa_dims.topk = 512;
    bd.qsa_dims.Hq = bd.Hq;
    bd.qsa_dims.Hkv = bd.Hkv;
    bd.qsa_dims.Dh = bd.Dh;
    bd.qsa_dims.rotary_dim = bd.rotary_dim;
    bd.qsa_dims.rope_theta = bd.rope_theta;
    bd.qsa_dims.eps = bd.eps;
    bd.qsa_dims.max_rows = bd.max_rows;
    bd.qsa_dims.kv_bits = bd.kv_bits;
    bd.qsa_dims.paged = true;
    bd.qsa_dims.bkeys_f16 = bd.bkeys_f16;

    auto make_t320_q4 = [&](uint32_t out, uint32_t in) {
        q4m::Q4W w = make_rand_q4(dev, out, in, 32u, rng, 0.02f, keepalive);
        const size_t tbytes = mi::TileQ4Cache::tile_nbytes(out, in, mi::TileKind::TILE320);
        id<MTLBuffer> tb = [dev newBufferWithLength:tbytes options:MTLResourceStorageModeShared];
        keepalive.push_back(tb);
        mi::TileQ4Cache::repack_tile320(
            w.w.host_ptr, w.s.host_ptr, w.b.host_ptr,
            out, in, static_cast<uint8_t*>([tb contents]));
        w.tile.buffer = tb;
        w.tile.offset = 0;
        w.tile.nbytes = tbytes;
        w.tile.dtype = mi::DType::U8;
        w.tile.host_ptr = static_cast<const uint8_t*>([tb contents]);
        return w;
    };

    constexpr int kRot = 6;
    std::vector<q4m::GdnWeights> gws(kRot);
    for (int i = 0; i < kRot; ++i) {
        gws[i].qkv = make_t320_q4(bd.C(), bd.D);
        gws[i].z   = make_t320_q4(bd.Hv * bd.Dv, bd.D);
        gws[i].a   = make_t320_q4(bd.Hv, bd.D);
        gws[i].b   = make_t320_q4(bd.Hv, bd.D);
        gws[i].out = make_t320_q4(bd.D, bd.Hv * bd.Dv);
        std::vector<float> cw(bd.C() * 4u, 0.1f), al(bd.Hv, 0.1f), dtb(bd.Hv, 0.0f), nm(bd.Dv, 1.0f);
        gws[i].conv_w = make_bf16_vec(dev, cw, keepalive);
        gws[i].A_log = make_bf16_vec(dev, al, keepalive);
        gws[i].dt_bias = make_bf16_vec(dev, dtb, keepalive);
        gws[i].norm = make_bf16_vec(dev, nm, keepalive);
    }

    std::vector<q4m::AttnWeights> aws(kRot);
    for (int i = 0; i < kRot; ++i) {
        aws[i].q = make_t320_q4(2u * bd.Hq * bd.Dh, bd.D);
        aws[i].k = make_t320_q4(bd.Hkv * bd.Dh, bd.D);
        aws[i].v = make_t320_q4(bd.Hkv * bd.Dh, bd.D);
        aws[i].o = make_t320_q4(bd.D, bd.Hq * bd.Dh);
        aws[i].idx.proj = make_t320_q4((bd.qsa_dims.IH + 1u) * bd.qsa_dims.ID, bd.D);
        aws[i].idx.proj_k = make_t320_q4(bd.qsa_dims.ID, bd.D);
        std::vector<float> qn(bd.Dh, 1.0f), kn(bd.Dh, 1.0f), iqn(bd.qsa_dims.ID, 1.0f), ikn(bd.qsa_dims.ID, 1.0f);
        aws[i].q_norm = make_bf16_vec(dev, qn, keepalive);
        aws[i].k_norm = make_bf16_vec(dev, kn, keepalive);
        aws[i].idx.q_ln = make_bf16_vec(dev, iqn, keepalive);
        aws[i].idx.k_ln = make_bf16_vec(dev, ikn, keepalive);
    }

    std::vector<const q4m::Q4W*> linears = {
        &gws[0].qkv, &gws[0].z, &gws[0].a, &gws[0].b, &gws[0].out,
        &aws[0].q, &aws[0].k, &aws[0].v, &aws[0].o, &aws[0].idx.proj, &aws[0].idx.proj_k
    };
    q4m::Branches br;
    br.init(dev, bd, linears, nullptr, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs(), &ctx);

    std::vector<q4m::GdnState> gss(kRot);
    std::vector<q4m::GdnVerify> gvs(kRot);
    for (int i = 0; i < kRot; ++i) {
        gss[i] = br.new_gdn_state();
        gvs[i] = br.new_gdn_verify();
    }

    const uint32_t max_pages = 600u;
    mi::RadixKvPool pool;
    pool.register_slab(0u, max_pages);
    std::vector<uint32_t> pages;
    std::vector<mi::RadixKvPool::CowCopyOp> cows;
    auto no_alloc = [](uint32_t, uint32_t) { return false; };
    pool.ensure_writable_range(pages, 0u, 18432u, cows, no_alloc);
    id<MTLBuffer> phys_pt = make_shared(dev, max_pages * 4u, keepalive);
    {
        uint32_t* pt = static_cast<uint32_t*>([phys_pt contents]);
        for (size_t i = 0; i < pages.size(); ++i) pt[i] = pool.packed_id(pages[i]);
    }
    const size_t slab_kv_sz = static_cast<size_t>(max_pages) * mi::RadixKvPool::PAGE_TOK * bd.Hkv * bd.Dh;
    const size_t slab_sb_sz = static_cast<size_t>(max_pages) * mi::RadixKvPool::PAGE_TOK * bd.Hkv * (bd.Dh / 64u) * 2u * sizeof(uint16_t);
    const size_t slab_bk_sz = static_cast<size_t>(max_pages) * (mi::RadixKvPool::PAGE_TOK / bd.qsa_dims.compress) * bd.qsa_dims.ID * sizeof(float);
    std::vector<q4m::KvCache> kvs(kRot);
    for (int i = 0; i < kRot; ++i) {
        auto& c = kvs[i];
        c = br.new_kv_cache(bd.kv_capacity);
        c.k_slabs[0]  = make_shared(dev, slab_kv_sz, keepalive);
        c.v_slabs[0]  = make_shared(dev, slab_kv_sz, keepalive);
        c.ks_slabs[0] = make_shared(dev, slab_sb_sz, keepalive);
        c.vs_slabs[0] = make_shared(dev, slab_sb_sz, keepalive);
        c.bk_slabs[0] = make_shared(dev, slab_bk_sz, keepalive);
        c.slab_table.k_slab[0]  = [(id<MTLBuffer>)c.k_slabs[0] gpuAddress];
        c.slab_table.v_slab[0]  = [(id<MTLBuffer>)c.v_slabs[0] gpuAddress];
        c.slab_table.ks_slab[0] = [(id<MTLBuffer>)c.ks_slabs[0] gpuAddress];
        c.slab_table.vs_slab[0] = [(id<MTLBuffer>)c.vs_slabs[0] gpuAddress];
        c.slab_table.bk_slab[0] = [(id<MTLBuffer>)c.bk_slabs[0] gpuAddress];
        std::memcpy([(id<MTLBuffer>)c.buf_slab_table contents], &c.slab_table, sizeof(q4m::Q4KvSlabTableHost));
        if (ctx.supports_residency_set()) {
            ctx.add_resident_allocations({c.k_slabs[0], c.v_slabs[0], c.ks_slabs[0], c.vs_slabs[0], c.bk_slabs[0]},
                                         /*commit_now=*/true);
        }
    }

    id<MTLBuffer> x_buf = make_shared(dev, 32u * bd.D * 2u, keepalive);
    id<MTLBuffer> y_buf = make_shared(dev, 32u * bd.D * 4u, keepalive);
    id<MTLBuffer> h_buf = make_shared(dev, 32u * bd.hc * bd.D * 4u, keepalive);
    id<MTLBuffer> inj_buf = make_shared(dev, 32u * bd.hc * 4u, keepalive);

    auto measure_gpu_ms = [&](int warmup, int iters, const std::function<void(id<MTLComputeCommandEncoder>)>& fn) -> double {
        for (int w = 0; w < warmup; ++w) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        double best = 1e9;
        for (int r = 0; r < iters; ++r) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if (ms < best) best = ms;
        }
        return best;
    };

    auto use_slabs = [&](id<MTLComputeCommandEncoder> enc, const q4m::KvCache& kc) {
        if (ctx.supports_residency_set()) return;
        __unsafe_unretained id<MTLResource> res[5] = {
            (id<MTLBuffer>)kc.k_slabs[0], (id<MTLBuffer>)kc.v_slabs[0],
            (id<MTLBuffer>)kc.ks_slabs[0], (id<MTLBuffer>)kc.vs_slabs[0], (id<MTLBuffer>)kc.bk_slabs[0]
        };
        [enc useResources:res count:5 usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
    };

    std::printf("\n=== GDN 30-Layer DRAM-Realistic Micro-Benchmark ===\n");
    for (uint32_t M : {1u, 8u, 16u, 24u, 32u}) {
        const uint32_t fl = (M == 1u) ? 0u : ((M <= 8u) ? 4u : 15u);
        const double lin_f0 = measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
            for (int l = 0; l < 30; ++l) {
                const int idx = l % kRot;
                br.encode_gdn(enc, gws[idx], gss[idx], x_buf, y_buf, M, h_buf, inj_buf,
                              &gvs[idx], 0u, nullptr);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        });
        const double lin_fl = measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
            for (int l = 0; l < 30; ++l) {
                const int idx = l % kRot;
                br.encode_gdn(enc, gws[idx], gss[idx], x_buf, y_buf, M, h_buf, inj_buf,
                              &gvs[idx], fl, &gvs[idx]);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        });
        const double t_core_lin = (M <= 16u) ? measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
            for (int l = 0; l < 30; ++l) {
                const int idx = l % kRot;
                br.encode_gdn_core(enc, gws[idx], gss[idx], x_buf, M, /*z_ready=*/true, 0u, nullptr);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }) : 0.0;
        const double t_commit15 = (M == 16u) ? measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
            for (int l = 0; l < 30; ++l) {
                const int idx = l % kRot;
                br.encode_gdn_commit(enc, gws[idx], gss[idx], gvs[idx], 15u, 16u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }) : 0.0;
        double tree_ms = 0.0;
        if (M >= 4u) {
            q4m::VerifyTree tr = q4m::VerifyTree::make_linear(M);
            tr.parent[M - 1u] = 0;
            tr.finalize();
            q4m::VerifyCommitPath cp = q4m::VerifyCommitPath::make_linear(std::min(fl, 8u));
            tree_ms = measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
                for (int l = 0; l < 30; ++l) {
                    const int idx = l % kRot;
                    br.encode_gdn_verify_tree(enc, gws[idx], gss[idx], x_buf, y_buf, tr, gvs[idx],
                                              h_buf, inj_buf, fl > 0u ? &cp : nullptr);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            });
        }
        std::printf("  GDN M=%2u | lin(fl=0)=%5.2f | lin(fl=%2u)=%5.2f | tree=%5.2f | core_only=%5.2f | commit15=%4.2f ms\n",
                    M, lin_f0, fl, lin_fl, tree_ms, t_core_lin, t_commit15);
    }

    std::printf("\n=== QSA Attention 10-Layer Breakdown (pos=512 dense, pos=2560/16384 sparse) ===\n");
    for (uint32_t pos : {512u, 2560u, 16384u}) {
        const char* tag = (pos < 2048u) ? "dense " : "sparse";
        for (uint32_t M : {8u, 16u, 24u, 32u}) {
            const double lin_ms = measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
                for (int l = 0; l < 10; ++l) {
                    const int idx = l % kRot;
                    use_slabs(enc, kvs[idx]);
                    br.encode_attn(enc, aws[idx], kvs[idx], x_buf, y_buf, M, pos, h_buf, inj_buf, phys_pt);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            });
            const double t_score = (pos >= 2048u) ? measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
                for (int l = 0; l < 10; ++l) {
                    const int idx = l % kRot;
                    use_slabs(enc, kvs[idx]);
                    br.qsa().encode_select(enc, kvs[idx].idx, M, pos, 1, phys_pt);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }) : 0.0;
            const double t_topk = (pos >= 2048u) ? measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
                for (int l = 0; l < 10; ++l) {
                    const int idx = l % kRot;
                    use_slabs(enc, kvs[idx]);
                    br.qsa().encode_select(enc, kvs[idx].idx, M, pos, 2, phys_pt);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }) : 0.0;
            const double t_qsa_attn = (pos >= 2048u) ? measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
                for (int l = 0; l < 10; ++l) {
                    const int idx = l % kRot;
                    use_slabs(enc, kvs[idx]);
                    br.qsa().encode_attn(enc, br.proj_buf(true, 0), kvs[idx].buf_slab_table, phys_pt, br.proj_buf(false, 1),
                                         br.core_out(), br.proj_buf(true, 1), M, pos, 1u);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }) : 0.0;
            std::printf("  QSA pos=%5u (%s) M=%2u | total=%4.2f | score=%4.2f | topk=%4.2f | qsa_attn(s=1)=%4.2f ms\n",
                        pos, tag, M, lin_ms, t_score, t_topk, t_qsa_attn);
        }
    }
    std::printf("\n=== Exact Per-Kernel Breakdown: GDN (30L) & QSA (10L, pos=2560 sparse) ===\n");
    {
        id<MTLLibrary> q4d_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_q4dec_m30.metallib");
        auto mk_pso = [&](const char* name, const std::vector<std::pair<uint32_t, uint32_t>>& u32s,
                          const std::vector<std::pair<uint32_t, bool>>& bs = {}) -> id<MTLComputePipelineState> {
            MTLFunctionConstantValues* fc = [[MTLFunctionConstantValues alloc] init];
            for (auto& kv : u32s) { uint32_t v = kv.second; [fc setConstantValue:&v type:MTLDataTypeUInt atIndex:kv.first]; }
            for (auto& kv : bs)   { bool v = kv.second;     [fc setConstantValue:&v type:MTLDataTypeBool atIndex:kv.first]; }
            NSError* err = nil;
            id<MTLFunction> fn = [q4d_lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:fc error:&err];
            if (!fn) return nil;
            MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
            desc.computeFunction = fn;
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            return [dev newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&err];
        };
        const uint32_t gdn_tot_n = bd.C() + bd.Hv * bd.Dv + 2u * bd.Hv;
        auto p_in8      = mk_pso("tfc_q4d_seg4_t320_m8_tn2",      {{mi::fc::FC_DIM_K, bd.D}, {mi::fc::FC_SEG_N0, bd.C()}, {mi::fc::FC_SEG_N1, bd.Hv*bd.Dv}, {mi::fc::FC_SEG_N2, bd.Hv}, {mi::fc::FC_SEG_N3, bd.Hv}});
        auto p_in16_k8  = mk_pso("tfc_q4d_seg4_t320_m16_tn2",     {{mi::fc::FC_DIM_K, bd.D}, {mi::fc::FC_SEG_N0, bd.C()}, {mi::fc::FC_SEG_N1, bd.Hv*bd.Dv}, {mi::fc::FC_SEG_N2, bd.Hv}, {mi::fc::FC_SEG_N3, bd.Hv}});
        auto p_in24_k8  = mk_pso("tfc_q4d_seg4_t320_m24_tn2_ks8", {{mi::fc::FC_DIM_K, bd.D}, {mi::fc::FC_SEG_N0, bd.C()}, {mi::fc::FC_SEG_N1, bd.Hv*bd.Dv}, {mi::fc::FC_SEG_N2, bd.Hv}, {mi::fc::FC_SEG_N3, bd.Hv}});
        auto p_out8_1   = mk_pso("tfc_q4d_out_inj_t320_m8_tn1",      {{mi::fc::FC_DIM_N, bd.D}, {mi::fc::FC_DIM_K, bd.Hv*bd.Dv}, {mi::fc::FC_HC_BRANCHES, bd.hc}});
        auto p_out16_k8 = mk_pso("tfc_q4d_out_inj_t320_m16_tn2_ks8", {{mi::fc::FC_DIM_N, bd.D}, {mi::fc::FC_DIM_K, bd.Hv*bd.Dv}, {mi::fc::FC_HC_BRANCHES, bd.hc}});
        auto p_out24_k8 = mk_pso("tfc_q4d_out_inj_t320_m24_tn2_ks8", {{mi::fc::FC_DIM_N, bd.D}, {mi::fc::FC_DIM_K, bd.Hv*bd.Dv}, {mi::fc::FC_HC_BRANCHES, bd.hc}});
        id<MTLBuffer> tmp_a = make_shared(dev, 32u * bd.Hv * 4u, keepalive);
        id<MTLBuffer> tmp_b = make_shared(dev, 32u * bd.Hv * 4u, keepalive);
        struct Qp { uint32_t M, N, K, pad; };
        auto bench_in = [&](id<MTLComputePipelineState> pso, uint32_t M, uint32_t bm, uint32_t tg) -> double {
            if (!pso) return -1.0;
            return measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
                Qp qp{M, gdn_tot_n, bd.D, 0u};
                [enc setComputePipelineState:pso];
                for (int l = 0; l < 30; ++l) {
                    const int idx = l % kRot;
                    bind_buffers(enc, {gws[idx].qkv.tile, gws[idx].z.tile, gws[idx].a.tile, gws[idx].b.tile,
                                       x_buf, gvs[idx].qkv[0], br.proj_buf(false, 1), tmp_a, tmp_b});
                    [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(gdn_tot_n / 16u, (M + bm - 1u) / bm, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            });
        };
        auto bench_out = [&](id<MTLComputePipelineState> pso, uint32_t M, uint32_t bn, uint32_t bm, uint32_t tg = 128u) -> double {
            if (!pso) return -1.0;
            return measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
                Qp qp{M, bd.D, bd.Hv * bd.Dv, 0u};
                [enc setComputePipelineState:pso];
                for (int l = 0; l < 30; ++l) {
                    const int idx = l % kRot;
                    bind_buffers(enc, {gws[idx].out.tile, br.core_out(), y_buf, h_buf, inj_buf});
                    [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(bd.D / bn, (M + bm - 1u) / bm, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            });
        };
        std::printf("  GDN30 in  M= 8: %.2f | M=16: %.2f | M=24: %.2f | M=32: %.2f ms\n",
                    bench_in(p_in8, 8u, 8u, 256u), bench_in(p_in16_k8, 16u, 16u, 256u),
                    bench_in(p_in24_k8, 24u, 24u, 256u), bench_in(p_in16_k8, 32u, 16u, 256u));
        std::printf("  GDN30 out M= 8: %.2f | M=16: %.2f | M=24: %.2f | M=32: %.2f ms\n",
                    bench_out(p_out8_1, 8u, 8u, 8u, 128u), bench_out(p_out16_k8, 16u, 16u, 16u, 256u),
                    bench_out(p_out24_k8, 24u, 16u, 24u, 256u), bench_out(p_out16_k8, 32u, 16u, 16u, 256u));
        auto p_cm16 = mk_pso("tfc_q4d_gdn_core_m16", {{mi::fc::FC_GDN_HK, bd.Hk}, {mi::fc::FC_GDN_HV, bd.Hv}}, {{mi::fc::FC_GATE_SIGMOID, true}});
        struct CoreRt { float eps_qk, eps_norm; uint32_t Dk, Dv, M, flush_keep, flags, pad; };
        for (uint32_t M : {8u, 16u, 24u, 32u}) {
            CoreRt cp0{1e-6f / float(bd.Dk), bd.eps, bd.Dk, bd.Dv, M, 0u, 1u, 0u};
            CoreRt cp15{1e-6f / float(bd.Dk), bd.eps, bd.Dk, bd.Dv, M, (M <= 8u ? 4u : 15u), 1u, 0u};
            auto run_c = [&](const CoreRt& cp) -> double {
                return measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:p_cm16];
                    for (int l = 0; l < 30; ++l) {
                        const int idx = l % kRot;
                        bind_buffers(enc, {gvs[idx].qkv[0], gws[idx].conv_w, gss[idx].conv, gss[idx].conv_next,
                                           tmp_a, tmp_b, gws[idx].A_log, gws[idx].dt_bias, gss[idx].ssm,
                                           br.proj_buf(false, 1), gws[idx].norm, br.core_out()});
                        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
                        bind_buffers(enc, {gss[idx].ssm, gvs[idx].qkv[1], gvs[idx].tape[1], gvs[idx].tape[0]}, 13);
                        [enc dispatchThreadgroups:MTLSizeMake(bd.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
            };
            std::printf("  GDN30 core_m16 M=%2u | fl=0: %.2f | fl=%2u: %.2f ms\n", M, run_c(cp0), cp15.flush_keep, run_c(cp15));
        }
        id<MTLBuffer> tmp_parto = make_shared(dev, 32768u * bd.Dh * 2u, keepalive);
        id<MTLBuffer> tmp_lse   = make_shared(dev, 32768u * 4u, keepalive);
        for (uint32_t M : {8u, 16u, 24u, 32u}) {
            const uint32_t pos = 2560u;
            measure_gpu_ms(1, 1, [&](id<MTLComputeCommandEncoder> enc) {
                use_slabs(enc, kvs[0]);
                br.qsa().encode_select(enc, kvs[0].idx, M, pos, 3, phys_pt);
            });
            auto bench_qsa = [&](uint32_t sp) -> double {
                return measure_gpu_ms(2, 5, [&](id<MTLComputeCommandEncoder> enc) {
                    for (int l = 0; l < 10; ++l) {
                        const int idx = l % kRot;
                        use_slabs(enc, kvs[idx]);
                        br.qsa().encode_attn(enc, br.proj_buf(true, 0), kvs[idx].buf_slab_table, phys_pt, br.proj_buf(false, 1),
                                             sp == 1u ? br.core_out() : tmp_parto, tmp_lse, M, pos, sp);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
            };
            std::printf("  QSA10 attn M=%2u | s4=%.2f | s10=%.2f ms\n", M, bench_qsa(4u), bench_qsa(10u));
        }
    }
}

void test_wave3_gdn_qsa_parity(mi::MetalContext& ctx) {
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ctx.queue();
    std::vector<id<MTLBuffer>> keepalive;
    std::mt19937 rng(777333);

    q4m::BranchDims bd{};
    bd.D = 512;
    bd.Hk = 4;
    bd.Hv = 8;
    bd.Dk = 128;
    bd.Dv = 128;
    bd.conv_kernel = 4;
    bd.Hq = 16;
    bd.Hkv = 2;
    bd.Dh = 256;
    bd.rotary_dim = 64;
    bd.rope_theta = 1e7f;
    bd.eps = 1e-6f;
    bd.gate_sigmoid = true;
    bd.max_rows = 64;
    bd.kv_capacity = 4096;
    bd.hc = 4;
    bd.kv_bits = 8;
    bd.paged_kv = true;
    bd.bkeys_f16 = false;
    bd.qsa = true;
    bd.q4_group_size = 32;
    bd.qsa_dims.D = bd.D;
    bd.qsa_dims.IH = 4;
    bd.qsa_dims.ID = 128;
    bd.qsa_dims.compress = 4;
    bd.qsa_dims.topk = 64;   // triggers sparse QSA at pos >= 260 (fast!)
    bd.qsa_dims.Hq = bd.Hq;
    bd.qsa_dims.Hkv = bd.Hkv;
    bd.qsa_dims.Dh = bd.Dh;
    bd.qsa_dims.rotary_dim = bd.rotary_dim;
    bd.qsa_dims.rope_theta = bd.rope_theta;
    bd.qsa_dims.eps = bd.eps;
    bd.qsa_dims.max_rows = bd.max_rows;
    bd.qsa_dims.kv_bits = bd.kv_bits;
    bd.qsa_dims.paged = true;
    bd.qsa_dims.bkeys_f16 = false;

    auto make_t320_q4 = [&](uint32_t out, uint32_t in) {
        q4m::Q4W w = make_rand_q4(dev, out, in, 32u, rng, 0.03f, keepalive);
        const size_t tbytes = mi::TileQ4Cache::tile_nbytes(out, in, mi::TileKind::TILE320);
        id<MTLBuffer> tb = [dev newBufferWithLength:tbytes options:MTLResourceStorageModeShared];
        keepalive.push_back(tb);
        mi::TileQ4Cache::repack_tile320(w.w.host_ptr, w.s.host_ptr, w.b.host_ptr,
                                        out, in, static_cast<uint8_t*>([tb contents]));
        w.tile.buffer = tb;
        w.tile.offset = 0;
        w.tile.nbytes = tbytes;
        w.tile.dtype = mi::DType::U8;
        w.tile.host_ptr = static_cast<const uint8_t*>([tb contents]);
        return w;
    };

    q4m::GdnWeights gw;
    gw.qkv = make_t320_q4(bd.C(), bd.D);
    gw.z   = make_t320_q4(bd.Hv * bd.Dv, bd.D);
    gw.a   = make_t320_q4(bd.Hv, bd.D);
    gw.b   = make_t320_q4(bd.Hv, bd.D);
    gw.out = make_t320_q4(bd.D, bd.Hv * bd.Dv);
    std::uniform_real_distribution<float> u(-0.25f, 0.25f);
    std::vector<float> cw(bd.C() * 4u), al(bd.Hv), dtb(bd.Hv), nm(bd.Dv, 1.0f);
    for (float& x : cw) x = u(rng);
    for (float& x : al) x = 0.2f + u(rng);
    for (float& x : dtb) x = u(rng);
    gw.conv_w = make_bf16_vec(dev, cw, keepalive);
    gw.A_log = make_bf16_vec(dev, al, keepalive);
    gw.dt_bias = make_bf16_vec(dev, dtb, keepalive);
    gw.norm = make_bf16_vec(dev, nm, keepalive);

    q4m::AttnWeights aw;
    aw.q = make_t320_q4(2u * bd.Hq * bd.Dh, bd.D);
    aw.k = make_t320_q4(bd.Hkv * bd.Dh, bd.D);
    aw.v = make_t320_q4(bd.Hkv * bd.Dh, bd.D);
    aw.o = make_t320_q4(bd.D, bd.Hq * bd.Dh);
    aw.idx.proj = make_t320_q4((bd.qsa_dims.IH + 1u) * bd.qsa_dims.ID, bd.D);
    aw.idx.proj_k = make_t320_q4(bd.qsa_dims.ID, bd.D);
    std::vector<float> qn(bd.Dh, 1.0f), kn(bd.Dh, 1.0f), iqn(bd.qsa_dims.ID, 1.0f), ikn(bd.qsa_dims.ID, 1.0f);
    aw.q_norm = make_bf16_vec(dev, qn, keepalive);
    aw.k_norm = make_bf16_vec(dev, kn, keepalive);
    aw.idx.q_ln = make_bf16_vec(dev, iqn, keepalive);
    aw.idx.k_ln = make_bf16_vec(dev, ikn, keepalive);

    std::vector<const q4m::Q4W*> linears = {
        &gw.qkv, &gw.z, &gw.a, &gw.b, &gw.out,
        &aw.q, &aw.k, &aw.v, &aw.o, &aw.idx.proj, &aw.idx.proj_k
    };
    q4m::Branches br;
    br.init(dev, bd, linears, nullptr, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs(), &ctx);

    // 1. GDN dv4 linear verify M=8, 16, 24, 32 with flush_keep=0 and 12 vs M=1 oracle!
    {
        std::vector<uint16_t> x_all(48u * bd.D);
        for (auto& h : x_all) h = f32_to_f16(u(rng));
        std::vector<float> inj_all(48u * bd.hc, 0.25f);
        id<MTLBuffer> xb = make_shared(dev, 48u * bd.D * 2u, keepalive);
        id<MTLBuffer> yb = make_shared(dev, 48u * bd.D * 4u, keepalive);
        id<MTLBuffer> hb = make_shared(dev, 48u * bd.hc * bd.D * 4u, keepalive);
        id<MTLBuffer> ib = make_shared(dev, 48u * bd.hc * 4u, keepalive);
        std::memcpy([ib contents], inj_all.data(), inj_all.size() * 4u);

        for (uint32_t M : {8u, 16u, 24u, 32u}) {
            q4m::GdnState gs_ref = br.new_gdn_state();
            q4m::GdnState gs_dv4 = br.new_gdn_state();
            q4m::GdnVerify gv_dv4 = br.new_gdn_verify();
            // Round 1: M_pre = 16 linear verify, commit keep = 12 fused into Round 2 (M rows)!
            const uint32_t M_pre = 16u, keep = 12u;
            std::vector<float> y_ref(M * bd.D, 0.0f);
            // Reference: M=1 sequential for keep + M tokens.
            for (uint32_t t = 0u; t < keep + M; ++t) {
                std::memcpy([xb contents], x_all.data() + size_t(t) * bd.D, bd.D * 2u);
                std::memset([hb contents], 0, bd.hc * bd.D * 4u);
                run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                    br.encode_gdn(enc, gw, gs_ref, xb, yb, 1u, hb, ib, nullptr, 0u, nullptr);
                });
                if (t >= keep) {
                    std::memcpy(y_ref.data() + size_t(t - keep) * bd.D, [yb contents], bd.D * 4u);
                }
            }
            // dv4 path: verify M_pre=16 (fl=0), then verify M (fl=keep=12), then commit M!
            std::memcpy([xb contents], x_all.data(), size_t(M_pre) * bd.D * 2u);
            std::memset([hb contents], 0, size_t(M_pre) * bd.hc * bd.D * 4u);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                br.encode_gdn(enc, gw, gs_dv4, xb, yb, M_pre, hb, ib, &gv_dv4, 0u, nullptr);
            });
            std::memcpy([xb contents], x_all.data() + size_t(keep) * bd.D, size_t(M) * bd.D * 2u);
            std::memset([hb contents], 0, size_t(M) * bd.hc * bd.D * 4u);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                br.encode_gdn(enc, gw, gs_dv4, xb, yb, M, hb, ib, &gv_dv4, keep, &gv_dv4);
            });
            const double y_err = max_abs_diff_f32(y_ref.data(), static_cast<const float*>([yb contents]), size_t(M) * bd.D);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                br.encode_gdn_commit(enc, gw, gs_dv4, gv_dv4, M, M);
            });
            const double ssm_err = max_abs_diff_f32(
                static_cast<const float*>([(id<MTLBuffer>)gs_ref.ssm contents]),
                static_cast<const float*>([(id<MTLBuffer>)gs_dv4.ssm contents]),
                size_t(bd.Hv) * bd.Dv * bd.Dk);
            const double conv_err = max_abs_diff_f32(
                static_cast<const float*>([(id<MTLBuffer>)gs_ref.conv contents]),
                static_cast<const float*>([(id<MTLBuffer>)gs_dv4.conv contents]),
                size_t(bd.conv_kernel - 1u) * bd.C());
            check(y_err < 2e-2 && ssm_err < 2e-3 && conv_err < 2e-3,
                  ("wave3_gdn_m16_t320_m" + std::to_string(M) + "_flush12_parity").c_str(),
                  std::max({y_err, ssm_err, conv_err}));
        }
    }

    // 1b. Q4_g64 Tile288 M=16, 24, 32 (seg4_t288_m16 + out_inj_t288_m16) parity vs M=1 oracle!
    {
        q4m::BranchDims bd64 = bd;
        bd64.q4_group_size = 64u;
        auto make_t288_q4 = [&](uint32_t out, uint32_t in) {
            q4m::Q4W w = make_rand_q4(dev, out, in, 64u, rng, 0.03f, keepalive);
            const size_t tbytes = mi::TileQ4Cache::tile_nbytes(out, in, mi::TileKind::TILE288);
            id<MTLBuffer> tb = [dev newBufferWithLength:tbytes options:MTLResourceStorageModeShared];
            keepalive.push_back(tb);
            mi::TileQ4Cache::repack_tile288(w.w.host_ptr, w.s.host_ptr, w.b.host_ptr,
                                            out, in, static_cast<uint8_t*>([tb contents]));
            w.tile.buffer = tb;
            w.tile.offset = 0;
            w.tile.nbytes = tbytes;
            w.tile.dtype = mi::DType::U8;
            w.tile.host_ptr = static_cast<const uint8_t*>([tb contents]);
            return w;
        };
        q4m::GdnWeights gw64 = gw;
        gw64.qkv = make_t288_q4(bd64.C(), bd64.D);
        gw64.z   = make_t288_q4(bd64.Hv * bd64.Dv, bd64.D);
        gw64.a   = make_t288_q4(bd64.Hv, bd64.D);
        gw64.b   = make_t288_q4(bd64.Hv, bd64.D);
        gw64.out = make_t288_q4(bd64.D, bd64.Hv * bd64.Dv);
        std::vector<const q4m::Q4W*> l64 = {&gw64.qkv, &gw64.z, &gw64.a, &gw64.b, &gw64.out};
        q4m::Branches br64;
        br64.init(dev, bd64, l64, nullptr, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs(), &ctx);

        std::vector<uint16_t> x64(32u * bd64.D);
        for (auto& h : x64) h = f32_to_f16(u(rng));
        std::vector<float> inj64(32u * bd64.hc, 0.25f);
        id<MTLBuffer> xb = make_shared(dev, 32u * bd64.D * 2u, keepalive);
        id<MTLBuffer> yb = make_shared(dev, 32u * bd64.D * 4u, keepalive);
        id<MTLBuffer> hb = make_shared(dev, 32u * bd64.hc * bd64.D * 4u, keepalive);
        id<MTLBuffer> ib = make_shared(dev, 32u * bd64.hc * 4u, keepalive);
        std::memcpy([ib contents], inj64.data(), inj64.size() * 4u);

        for (uint32_t M : {16u, 24u, 32u}) {
            q4m::GdnState gs_ref = br64.new_gdn_state();
            q4m::GdnState gs_t288 = br64.new_gdn_state();
            q4m::GdnVerify gv_t288 = br64.new_gdn_verify();
            std::vector<float> y_ref(M * bd64.D, 0.0f), h_ref(M * bd64.hc * bd64.D, 0.0f);
            for (uint32_t t = 0u; t < M; ++t) {
                std::memcpy([xb contents], x64.data() + size_t(t) * bd64.D, bd64.D * 2u);
                std::memset([hb contents], 0, bd64.hc * bd64.D * 4u);
                run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                    br64.encode_gdn(enc, gw64, gs_ref, xb, yb, 1u, hb, ib, nullptr, 0u, nullptr);
                });
                std::memcpy(y_ref.data() + size_t(t) * bd64.D, [yb contents], bd64.D * 4u);
                std::memcpy(h_ref.data() + size_t(t) * bd64.hc * bd64.D, [hb contents], bd64.hc * bd64.D * 4u);
            }
            std::memcpy([xb contents], x64.data(), size_t(M) * bd64.D * 2u);
            std::memset([hb contents], 0, size_t(M) * bd64.hc * bd64.D * 4u);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                br64.encode_gdn(enc, gw64, gs_t288, xb, yb, M, hb, ib, &gv_t288, 0u, nullptr);
            });
            const double y_err = max_abs_diff_f32(y_ref.data(), static_cast<const float*>([yb contents]), size_t(M) * bd64.D);
            const double h_err = max_abs_diff_f32(h_ref.data(), static_cast<const float*>([hb contents]), size_t(M) * bd64.hc * bd64.D);
            check(y_err < 2e-2 && h_err < 2e-2,
                  ("wave3_gdn_t288_m" + std::to_string(M) + "_parity").c_str(), std::max(y_err, h_err));
        }
    }

    // 2. QSA union4 linear & tree sparse parity at pos=320 (topk=64 -> 80+ blocks, sparse!) vs M=1 oracle!
    {
        const uint32_t max_pages = 32u;
        mi::RadixKvPool pool_ref, pool_u4;
        pool_ref.register_slab(0u, max_pages);
        pool_u4.register_slab(0u, max_pages);
        std::vector<uint32_t> pages_ref, pages_u4;
        std::vector<mi::RadixKvPool::CowCopyOp> cows;
        auto no_alloc = [](uint32_t, uint32_t) { return false; };
        pool_ref.ensure_writable_range(pages_ref, 0u, 512u, cows, no_alloc);
        pool_u4.ensure_writable_range(pages_u4, 0u, 512u, cows, no_alloc);
        id<MTLBuffer> pt_ref = make_shared(dev, max_pages * 4u, keepalive);
        id<MTLBuffer> pt_u4  = make_shared(dev, max_pages * 4u, keepalive);
        for (size_t i = 0; i < pages_ref.size(); ++i) {
            static_cast<uint32_t*>([pt_ref contents])[i] = pool_ref.packed_id(pages_ref[i]);
            static_cast<uint32_t*>([pt_u4 contents])[i]  = pool_u4.packed_id(pages_u4[i]);
        }
        auto alloc_kv = [&]() {
            q4m::KvCache c = br.new_kv_cache(bd.kv_capacity);
            const size_t kv_sz = size_t(max_pages) * 32u * bd.Hkv * bd.Dh;
            const size_t sb_sz = size_t(max_pages) * 32u * bd.Hkv * 4u * 4u;
            const size_t bk_sz = size_t(max_pages) * 8u * bd.qsa_dims.ID * 4u;
            c.k_slabs[0]  = make_shared(dev, kv_sz, keepalive);
            c.v_slabs[0]  = make_shared(dev, kv_sz, keepalive);
            c.ks_slabs[0] = make_shared(dev, sb_sz, keepalive);
            c.vs_slabs[0] = make_shared(dev, sb_sz, keepalive);
            c.bk_slabs[0] = make_shared(dev, bk_sz, keepalive);
            c.slab_table.k_slab[0]  = [(id<MTLBuffer>)c.k_slabs[0] gpuAddress];
            c.slab_table.v_slab[0]  = [(id<MTLBuffer>)c.v_slabs[0] gpuAddress];
            c.slab_table.ks_slab[0] = [(id<MTLBuffer>)c.ks_slabs[0] gpuAddress];
            c.slab_table.vs_slab[0] = [(id<MTLBuffer>)c.vs_slabs[0] gpuAddress];
            c.slab_table.bk_slab[0] = [(id<MTLBuffer>)c.bk_slabs[0] gpuAddress];
            std::memcpy([(id<MTLBuffer>)c.buf_slab_table contents], &c.slab_table, sizeof(q4m::Q4KvSlabTableHost));
            if (ctx.supports_residency_set()) {
                ctx.add_resident_allocations({c.k_slabs[0], c.v_slabs[0], c.ks_slabs[0], c.vs_slabs[0], c.bk_slabs[0]}, true);
            }
            return c;
        };
        q4m::KvCache kv_ref = alloc_kv();
        q4m::KvCache kv_u4  = alloc_kv();
        auto use_s = [&](id<MTLComputeCommandEncoder> enc, const q4m::KvCache& kc) {
            if (ctx.supports_residency_set()) return;
            __unsafe_unretained id<MTLResource> res[5] = {
                (id<MTLBuffer>)kc.k_slabs[0], (id<MTLBuffer>)kc.v_slabs[0],
                (id<MTLBuffer>)kc.ks_slabs[0], (id<MTLBuffer>)kc.vs_slabs[0], (id<MTLBuffer>)kc.bk_slabs[0]
            };
            [enc useResources:res count:5 usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
        };

        const uint32_t pre_pos = 318u; // crosses block boundary at 320!
        std::vector<uint16_t> x_pre(pre_pos * bd.D);
        for (auto& h : x_pre) h = f32_to_f16(u(rng));
        id<MTLBuffer> x_pre_b = make_shared(dev, size_t(pre_pos) * bd.D * 2u, keepalive);
        id<MTLBuffer> y_pre_b = make_shared(dev, size_t(pre_pos) * bd.D * 4u, keepalive);
        std::memcpy([x_pre_b contents], x_pre.data(), x_pre.size() * 2u);
        for (uint32_t p0 = 0u; p0 < pre_pos; p0 += 64u) {
            const uint32_t chunk = std::min(64u, pre_pos - p0);
            id<MTLBuffer> xc = make_shared(dev, size_t(chunk) * bd.D * 2u, keepalive);
            std::memcpy([xc contents], x_pre.data() + size_t(p0) * bd.D, size_t(chunk) * bd.D * 2u);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                use_s(enc, kv_ref);
                br.encode_attn(enc, aw, kv_ref, xc, y_pre_b, chunk, p0, nil, nil, pt_ref);
            });
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                use_s(enc, kv_u4);
                br.encode_attn(enc, aw, kv_u4, xc, y_pre_b, chunk, p0, nil, nil, pt_u4);
            });
        }

        // Linear sparse M=16 at pos=318: union4 vs M=1 sequential oracle
        const uint32_t M_lin = 16u;
        std::vector<uint16_t> x_lin(M_lin * bd.D);
        for (auto& h : x_lin) h = f32_to_f16(u(rng));
        id<MTLBuffer> xl = make_shared(dev, size_t(M_lin) * bd.D * 2u, keepalive);
        id<MTLBuffer> yl = make_shared(dev, size_t(M_lin) * bd.D * 4u, keepalive);
        id<MTLBuffer> x1 = make_shared(dev, bd.D * 2u, keepalive);
        id<MTLBuffer> y1 = make_shared(dev, bd.D * 4u, keepalive);
        std::memcpy([xl contents], x_lin.data(), x_lin.size() * 2u);
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            use_s(enc, kv_u4);
            br.encode_attn(enc, aw, kv_u4, xl, yl, M_lin, pre_pos, nil, nil, pt_u4);
        });
        std::vector<float> y_lin_ref(M_lin * bd.D);
        for (uint32_t t = 0u; t < M_lin; ++t) {
            std::memcpy([x1 contents], x_lin.data() + size_t(t) * bd.D, bd.D * 2u);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                use_s(enc, kv_ref);
                br.encode_attn(enc, aw, kv_ref, x1, y1, 1u, pre_pos + t, nil, nil, pt_ref);
            });
            std::memcpy(y_lin_ref.data() + size_t(t) * bd.D, [y1 contents], bd.D * 4u);
        }
        const double qsa_lin_err = max_abs_diff_f32(y_lin_ref.data(), static_cast<const float*>([yl contents]), size_t(M_lin) * bd.D);
        check(qsa_lin_err < 2e-2, "wave3_qsa_wave_splits_linear_m16_sparse_parity", qsa_lin_err);

        // Tree sparse M=16 (branching, crossing block boundary) at pos=318+16=334: union4_tree vs M=1 oracle!
        const uint32_t t_pos = pre_pos + M_lin;
        q4m::VerifyTree tr;
        tr.n_nodes = 16u;
        // Root 0, spine 0->1->2->3->4->5->6->7, alt branch 0->8->9->10, branch 2->11->12->13, branch 4->14->15
        const int pars[16] = {-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 2, 11, 12, 4, 14};
        for (uint32_t i = 0u; i < 16u; ++i) tr.parent[i] = pars[i];
        tr.finalize();
        std::vector<uint16_t> x_tr(16u * bd.D);
        for (auto& h : x_tr) h = f32_to_f16(u(rng));
        std::memcpy([xl contents], x_tr.data(), x_tr.size() * 2u);
        run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
            use_s(enc, kv_u4);
            br.encode_attn_tree(enc, aw, kv_u4, xl, yl, tr, t_pos, nil, nil, pt_u4);
        });
        const float* y_tr_out = static_cast<const float*>([yl contents]);
        // Check a deep alt branch P = [0, 1, 2, 11, 12, 13] against sequential M=1 oracle!
        const uint32_t branch[] = {0u, 1u, 2u, 11u, 12u, 13u};
        double max_tr_err = 0.0;
        for (uint32_t d_i = 0u; d_i < 6u; ++d_i) {
            const uint32_t node = branch[d_i];
            std::memcpy([x1 contents], x_tr.data() + size_t(node) * bd.D, bd.D * 2u);
            run_cb(queue, [&](id<MTLComputeCommandEncoder> enc) {
                use_s(enc, kv_ref);
                br.encode_attn(enc, aw, kv_ref, x1, y1, 1u, t_pos + d_i, nil, nil, pt_ref);
            });
            const double err = max_abs_diff_f32(y_tr_out + size_t(node) * bd.D, static_cast<const float*>([y1 contents]), bd.D);
            max_tr_err = std::max(max_tr_err, err);
        }
        check(max_tr_err < 2e-2, "wave3_qsa_wave_splits_tree_m16_sparse_parity", max_tr_err);
    }
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        bool do_bench = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        }
        std::printf("=== Qwen4 Tree-Structured Verification GPU Tests ===\n");
        try {
            mi::MetalContext ctx;
            if (do_bench) {
                bench_gdn_and_qsa(ctx);
                return 0;
            }
            test_gdn_and_attn_trees(ctx);
            test_ple_conv_tree(ctx);
            test_paged_kv_cross_page_tree_commit(ctx);
            test_wave3_gdn_qsa_parity(ctx);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[FATAL] %s\n", ex.what());
            return 1;
        }
        std::printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
        return (g_fail == 0) ? 0 : 1;
    }
}
