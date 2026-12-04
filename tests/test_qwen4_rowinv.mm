// Qwen4-35B-A3B row invariance: every part the model runs on 1..8 rows (decode, speculative verify) must give each row
// the same bits as a call on that row alone, so that verifying k draft tokens in one call of k + 1 rows reproduces
// plain one-token-at-a-time greedy decoding exactly. For M = 2..8 rows of random inputs, each part runs once on the M
// rows and M times on one row (carrying the recurrent, KV, PLE and conv state from row to row), and the outputs and
// final states are compared bit for bit:
//   linear    Branches::encode_linear for every GDN and attention weight of layers 0 and 3
//   gdn       Branches::encode_gdn (layer 0) after a 7-row prefix: output, conv taps, delta-rule state; the speculative
//             verify (GdnVerify) and encode_gdn_commit of 1, about half and all rows: outputs and the row after
//   attn      Branches::encode_attn (layer 3) after a 37-row and a 1000-row prefix: output
//   hc        HyperConn::encode_mix (layer 0 attn_hc: x and inject) and encode_final (the model's mixer), row-invariant mode
//   moe       Moe::encode (layer 0)
//   ple       Ple::prepare + Ple::encode (layer 1) after a 5-token prefix: h, then a following 1-row step; mark, keep(n)
//             and encode_keep (speculative verify): the kept rows and the next token
//   head      Branches::encode_head_argmax_rows against encode_head_argmax: logits and argmax
// Loads only the weights of these layers and lm_head.
//   test_qwen4_rowinv MODEL_DIR
// Exit status 0 when every compared word is equal.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"
#include "qwen4.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

struct Ctx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLBuffer> shared(size_t bytes) const {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
        std::memset([b contents], 0, [b length]);
        return b;
    }
    void run(const std::function<void(id<MTLComputeCommandEncoder>)>& fn) const {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        fn(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(std::string("command buffer failed: ") + (cb.error ? [[cb.error localizedDescription] UTF8String] : "?"));
    }
};

int g_fail = 0;

// Words of a and b (n 32-bit or 16-bit words) that differ.
void check(const std::string& what, const void* a, const void* b, size_t bytes) {
    size_t ne = 0;
    const uint8_t* x = static_cast<const uint8_t*>(a);
    const uint8_t* y = static_cast<const uint8_t*>(b);
    for (size_t i = 0; i < bytes; i += 2) ne += std::memcmp(x + i, y + i, 2) != 0;
    std::printf("  %-44s %s", what.c_str(), ne == 0 ? "equal\n" : "");
    if (ne != 0) {
        std::printf("%zu of %zu 16-bit words differ\n", ne, bytes / 2);
        ++g_fail;
    }
}

void fill_half(id<MTLBuffer> b, size_t n, std::mt19937& rng, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    _Float16* p = static_cast<_Float16*>([b contents]);
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<_Float16>(nd(rng));
}
void fill_float(id<MTLBuffer> b, size_t n, std::mt19937& rng, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    float* p = static_cast<float*>([b contents]);
    for (size_t i = 0; i < n; ++i) p[i] = nd(rng);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL_DIR\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        try {
            const std::string model_dir = argv[1];
            mi::MetalContext mctx;
            Ctx C;
            C.dev = (id<MTLDevice>)mctx.device();
            C.queue = (id<MTLCommandQueue>)mctx.queue();
            mi::SafetensorsStore st;
            st.load_dir_only(mctx.device(), model_dir,
                             {"model.layers.0.", "model.layers.3.self_attn.", "model.layers.1.ple.", "model.hyper_connection_mixer.",
                              "lm_head."},
                             true, true);
            const q4m::GdnWeights gw = q4m::load_gdn(st, "model.layers.0.linear_attn");
            const q4m::AttnWeights aw = q4m::load_attn(st, "model.layers.3.self_attn");
            const q4m::HcWeights hcw = q4m::load_hc(st, "model.layers.0.attn_hyper_connection");
            const q4m::HcWeights fin = q4m::load_hc(st, "model.hyper_connection_mixer");
            const q4m::MoeWeights mw = q4m::load_moe(st, "model.layers.0.mlp");
            const q4m::Q4W lm = q4m::load_q4w(st, "lm_head");
            q4m::BranchDims bd;
            q4m::Dims dm;
            q4m::Branches br;
            br.init(C.dev, bd, {&gw.qkv, &gw.z, &gw.out, &aw.q, &aw.k, &aw.v, &aw.o}, &lm, mctx.estimated_gpu_cores(),
                    mctx.estimated_bandwidth_gbs());
            q4m::HyperConn hc;
            hc.init(C.dev, dm);
            hc.set_row_invariant(true);   // as in a speculative verify call
            q4m::Moe moe;
            moe.init(C.dev, dm);
            q4m::PleConfig pc;
            q4m::Ple ple;
            ple.init(C.dev, model_dir, st, pc, dm);

            const uint32_t D = dm.D, HC = dm.HC, V = lm.out;
            std::mt19937 rng(1234);
            id<MTLBuffer> x = C.shared(size_t(dm.max_rows) * 8192 * 2), y = C.shared(size_t(dm.max_rows) * 16384 * 4),
                          y1 = C.shared(size_t(dm.max_rows) * 16384 * 4), h = C.shared(size_t(dm.max_rows) * HC * D * 4),
                          h1 = C.shared(size_t(dm.max_rows) * HC * D * 4), inj = C.shared(size_t(dm.max_rows) * HC * 4),
                          inj1 = C.shared(size_t(dm.max_rows) * HC * 4), lg = C.shared(size_t(8) * V * 4),
                          lg1 = C.shared(size_t(8) * V * 4), am = C.shared(64), am1 = C.shared(64);

            for (uint32_t M : {2u, 3u, 4u, 5u, 8u}) {
                std::printf("M = %u\n", M);
                // ---- linear layers
                for (const q4m::Q4W* w : {&gw.qkv, &gw.z, &gw.out, &aw.q, &aw.k, &aw.v, &aw.o}) {
                    fill_half(x, size_t(M) * w->in, rng, 1.0f);
                    C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_linear(e, *w, x, 0, y, 0, M); });
                    for (uint32_t m = 0; m < M; ++m)
                        C.run([&](id<MTLComputeCommandEncoder> e) {
                            br.encode_linear(e, *w, x, size_t(m) * w->in * 2, y1, size_t(m) * w->out * 4, 1);
                        });
                    check("linear " + std::to_string(w->out) + " x " + std::to_string(w->in), [y contents], [y1 contents],
                          size_t(M) * w->out * 4);
                }
                // ---- Gated DeltaNet, after a 7-row prefix
                {
                    q4m::GdnState s = br.new_gdn_state(), s1 = br.new_gdn_state();
                    fill_half(x, size_t(7) * D, rng, 1.0f);
                    for (const q4m::GdnState* t : {&s, &s1})
                        C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_gdn(e, gw, *t, x, y, 7); });
                    fill_half(x, size_t(M) * D, rng, 1.0f);
                    C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_gdn(e, gw, s, x, y, M); });
                    std::vector<float> yb(static_cast<const float*>([y contents]), static_cast<const float*>([y contents]) + size_t(M) * D);
                    id<MTLBuffer> xr = C.shared(D * 2);
                    for (uint32_t m = 0; m < M; ++m) {
                        std::memcpy([xr contents], static_cast<const uint8_t*>([x contents]) + size_t(m) * D * 2, D * 2);
                        C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_gdn(e, gw, s1, xr, y1, 1); });
                        check("gdn out row " + std::to_string(m), yb.data() + size_t(m) * D, [y1 contents], D * 4);
                    }
                    check("gdn conv taps", [(id<MTLBuffer>)s.conv contents], [(id<MTLBuffer>)s1.conv contents], [(id<MTLBuffer>)s.conv length]);
                    check("gdn delta-rule state", [(id<MTLBuffer>)s.ssm contents], [(id<MTLBuffer>)s1.ssm contents], [(id<MTLBuffer>)s.ssm length]);
                }
                // ---- Gated DeltaNet speculative verify (GdnVerify), then the commit of the first `keep` rows, then one more
                //      row: against one-row calls
                for (uint32_t keep : {1u, (M + 1u) / 2u, M}) {
                    q4m::GdnState s = br.new_gdn_state(), s1 = br.new_gdn_state();
                    q4m::GdnVerify v = br.new_gdn_verify();
                    fill_half(x, size_t(7) * D, rng, 1.0f);
                    for (const q4m::GdnState* t : {&s, &s1})
                        C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_gdn(e, gw, *t, x, y, 7); });
                    fill_half(x, size_t(M + 1) * D, rng, 1.0f);
                    C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_gdn(e, gw, s, x, y, M, &v); });
                    std::vector<float> yb(static_cast<const float*>([y contents]), static_cast<const float*>([y contents]) + size_t(M) * D);
                    C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_gdn_commit(e, s, v, keep, M); });
                    if (keep == M) std::swap(s.ssm, v.ssm);
                    id<MTLBuffer> xr = C.shared(D * 2), xn = C.shared(D * 2);
                    std::memcpy([xn contents], static_cast<const uint8_t*>([x contents]) + size_t(M) * D * 2, D * 2);
                    C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_gdn(e, gw, s, xn, y, 1); });   // the next row
                    std::vector<float> yn(static_cast<const float*>([y contents]), static_cast<const float*>([y contents]) + D);
                    for (uint32_t m = 0; m < M; ++m) {
                        std::memcpy([xr contents], static_cast<const uint8_t*>([x contents]) + size_t(m) * D * 2, D * 2);
                        C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_gdn(e, gw, s1, xr, y1, 1); });
                        check("gdn verify out row " + std::to_string(m), yb.data() + size_t(m) * D, [y1 contents], D * 4);
                        if (m + 1 == keep) {   // s1 now holds the state after the kept rows: the next row on it
                            q4m::GdnState s2 = br.new_gdn_state();
                            for (int b = 0; b < 2; ++b) {
                                id<MTLBuffer> src = (id<MTLBuffer>)(b == 0 ? s1.conv : s1.ssm), dst = (id<MTLBuffer>)(b == 0 ? s2.conv : s2.ssm);
                                std::memcpy([dst contents], [src contents], [src length]);
                            }
                            C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_gdn(e, gw, s2, xn, y1, 1); });
                            const std::string tag = "gdn commit " + std::to_string(keep) + " of " + std::to_string(M) + ", next row";
                            check(tag, yn.data(), [y1 contents], D * 4);
                            check(tag + " conv taps", [(id<MTLBuffer>)s.conv contents], [(id<MTLBuffer>)s2.conv contents], [(id<MTLBuffer>)s.conv length]);
                            check(tag + " state", [(id<MTLBuffer>)s.ssm contents], [(id<MTLBuffer>)s2.ssm contents], [(id<MTLBuffer>)s.ssm length]);
                        }
                    }
                }
                // ---- attention, after a 37-row and after a 1000-row prefix (several KV splits per row)
                for (uint32_t P : {37u, 1000u}) {
                    q4m::KvCache kv = br.new_kv_cache();
                    for (uint32_t p0 = 0; p0 < P; p0 += 500u) {
                        const uint32_t n = std::min(500u, P - p0);
                        fill_half(x, size_t(n) * D, rng, 1.0f);
                        C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_attn(e, aw, kv, x, y, n, p0); });
                    }
                    fill_half(x, size_t(M) * D, rng, 1.0f);
                    C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_attn(e, aw, kv, x, y, M, P); });
                    std::vector<float> yb(static_cast<const float*>([y contents]), static_cast<const float*>([y contents]) + size_t(M) * D);
                    id<MTLBuffer> xr = C.shared(D * 2);
                    for (uint32_t m = 0; m < M; ++m) {
                        std::memcpy([xr contents], static_cast<const uint8_t*>([x contents]) + size_t(m) * D * 2, D * 2);
                        C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_attn(e, aw, kv, xr, y1, 1, P + m); });
                        check("attn out row " + std::to_string(m) + " at " + std::to_string(P + m), yb.data() + size_t(m) * D,
                              [y1 contents], D * 4);
                    }
                }
                // ---- hyper-connection mix and final mixer
                {
                    fill_float(h, size_t(M) * HC * D, rng, 1.0f);
                    C.run([&](id<MTLComputeCommandEncoder> e) { hc.encode_mix(e, hcw, h, x, inj, M); });
                    for (uint32_t m = 0; m < M; ++m) {
                        std::memcpy([h1 contents], static_cast<const uint8_t*>([h contents]) + size_t(m) * HC * D * 4, size_t(HC) * D * 4);
                        C.run([&](id<MTLComputeCommandEncoder> e) { hc.encode_mix(e, hcw, h1, y1, inj1, 1); });
                        check("hc mix x row " + std::to_string(m), static_cast<const uint8_t*>([x contents]) + size_t(m) * D * 2, [y1 contents], D * 2);
                        check("hc mix inject row " + std::to_string(m), static_cast<const uint8_t*>([inj contents]) + size_t(m) * HC * 4,
                              [inj1 contents], HC * 4);
                    }
                    C.run([&](id<MTLComputeCommandEncoder> e) { hc.encode_final(e, fin, h, x, M); });
                    for (uint32_t m = 0; m < M; ++m) {
                        std::memcpy([h1 contents], static_cast<const uint8_t*>([h contents]) + size_t(m) * HC * D * 4, size_t(HC) * D * 4);
                        C.run([&](id<MTLComputeCommandEncoder> e) { hc.encode_final(e, fin, h1, y1, 1); });
                        check("hc final row " + std::to_string(m), static_cast<const uint8_t*>([x contents]) + size_t(m) * D * 2, [y1 contents], D * 2);
                    }
                }
                // ---- MoE
                {
                    fill_half(x, size_t(M) * D, rng, 1.0f);
                    C.run([&](id<MTLComputeCommandEncoder> e) { moe.encode(e, mw, x, y, M); });
                    id<MTLBuffer> xr = C.shared(D * 2);
                    for (uint32_t m = 0; m < M; ++m) {
                        std::memcpy([xr contents], static_cast<const uint8_t*>([x contents]) + size_t(m) * D * 2, D * 2);
                        C.run([&](id<MTLComputeCommandEncoder> e) { moe.encode(e, mw, xr, y1, 1); });
                        check("moe row " + std::to_string(m), static_cast<const uint8_t*>([y contents]) + size_t(m) * D * 4, [y1 contents], D * 4);
                    }
                }
                // ---- PLE, after a 5-token prefix; then one more 1-row step on each side (conv state)
                {
                    std::uniform_int_distribution<int> tok(0, int(pc.vocab_size) - 1);
                    std::vector<int> ids(5 + M + 1);
                    for (int& t : ids) t = tok(rng);
                    const size_t row = size_t(HC) * D * 4;
                    id<MTLBuffer> pre = C.shared(5 * row), hp = C.shared(5 * row), hl = C.shared(row);
                    fill_float(pre, size_t(5) * HC * D, rng, 1.0f);
                    fill_float(h1, size_t(M + 1) * HC * D, rng, 1.0f);   // the M rows and one more, kept unchanged
                    auto prefix = [&]() {
                        ple.reset();
                        std::memcpy([hp contents], [pre contents], 5 * row);
                        ple.prepare(ids.data(), 5);
                        C.run([&](id<MTLComputeCommandEncoder> e) { ple.encode(e, hp, 5); });
                    };
                    // M rows in one call, then the next row.
                    prefix();
                    std::memcpy([h contents], [h1 contents], (M + 1) * row);
                    ple.prepare(ids.data() + 5, M);
                    C.run([&](id<MTLComputeCommandEncoder> e) { ple.encode(e, h, M); });
                    std::memcpy([hl contents], static_cast<const uint8_t*>([h contents]) + M * row, row);
                    ple.prepare(ids.data() + 5 + M, 1);
                    C.run([&](id<MTLComputeCommandEncoder> e) { ple.encode(e, hl, 1); });
                    std::memcpy(static_cast<uint8_t*>([h contents]) + M * row, [hl contents], row);
                    // One row per call from the same prefix.
                    prefix();
                    for (uint32_t m = 0; m <= M; ++m) {
                        std::memcpy([hl contents], static_cast<const uint8_t*>([h1 contents]) + m * row, row);
                        ple.prepare(ids.data() + 5 + m, 1);
                        C.run([&](id<MTLComputeCommandEncoder> e) { ple.encode(e, hl, 1); });
                        check(std::string("ple h row ") + std::to_string(m) + (m == M ? " (next step)" : ""),
                              static_cast<const uint8_t*>([h contents]) + m * row, [hl contents], row);
                    }
                }
                // ---- PLE speculative verify: mark, M rows in one call, keep(n), encode_keep, then the next token; against
                //      one row per call over the first n tokens and the next one
                for (uint32_t keep : {1u, M - 1u}) {
                    if (keep == 0) continue;
                    std::uniform_int_distribution<int> tok(0, int(pc.vocab_size) - 1);
                    std::vector<int> ids(5 + M), nxt{tok(rng)};
                    for (int& t : ids) t = tok(rng);
                    const size_t row = size_t(HC) * D * 4;
                    id<MTLBuffer> pre = C.shared(5 * row), hp = C.shared(5 * row), hl = C.shared(row), hn = C.shared(row);
                    fill_float(pre, size_t(5) * HC * D, rng, 1.0f);
                    fill_float(h1, size_t(M) * HC * D, rng, 1.0f);
                    fill_float(hn, size_t(HC) * D, rng, 1.0f);
                    auto prefix = [&]() {
                        ple.reset();
                        std::memcpy([hp contents], [pre contents], 5 * row);
                        ple.prepare(ids.data(), 5);
                        C.run([&](id<MTLComputeCommandEncoder> e) { ple.encode(e, hp, 5); });
                    };
                    prefix();
                    std::memcpy([h contents], [h1 contents], M * row);
                    ple.mark();
                    ple.prepare(ids.data() + 5, M);
                    C.run([&](id<MTLComputeCommandEncoder> e) { ple.encode(e, h, M); });
                    ple.keep(keep);
                    std::memcpy([hl contents], [hn contents], row);
                    ple.prepare(nxt.data(), 1);
                    C.run([&](id<MTLComputeCommandEncoder> e) {
                        ple.encode_keep(e);
                        ple.encode(e, hl, 1);
                    });
                    std::vector<uint8_t> got(static_cast<const uint8_t*>([hl contents]), static_cast<const uint8_t*>([hl contents]) + row);
                    prefix();
                    for (uint32_t m = 0; m < keep; ++m) {
                        std::memcpy([hl contents], static_cast<const uint8_t*>([h1 contents]) + m * row, row);
                        ple.prepare(ids.data() + 5 + m, 1);
                        C.run([&](id<MTLComputeCommandEncoder> e) { ple.encode(e, hl, 1); });
                        check("ple verify h row " + std::to_string(m), static_cast<const uint8_t*>([h contents]) + m * row, [hl contents], row);
                    }
                    std::memcpy([hl contents], [hn contents], row);
                    ple.prepare(nxt.data(), 1);
                    C.run([&](id<MTLComputeCommandEncoder> e) { ple.encode(e, hl, 1); });
                    check("ple keep " + std::to_string(keep) + " of " + std::to_string(M) + ", next token", got.data(), [hl contents], row);
                }
                // ---- LM head: M rows in one encoder (as the verify call records them: chunks of kRowsMax rows back to
                //      back) against one row at a time
                {
                    // Row m at scale 1 + m: a row reading another row's argmax scratch would get a different argmax.
                    std::vector<float> rs(M);
                    for (uint32_t m = 0; m < M; ++m) rs[m] = 1.0f + float(m);
                    {
                        std::normal_distribution<float> nd(0.0f, 1.0f);
                        _Float16* p = static_cast<_Float16*>([x contents]);
                        for (size_t i = 0; i < size_t(M) * D; ++i) p[i] = static_cast<_Float16>(nd(rng) * rs[i / D]);
                    }
                    C.run([&](id<MTLComputeCommandEncoder> e) { br.encode_head_argmax_rows(e, lm, x, lg, am, M); });
                    for (uint32_t m = 0; m < M; ++m)
                        C.run([&](id<MTLComputeCommandEncoder> e) {
                            br.encode_head_argmax(e, lm, x, size_t(m) * D * 2, lg1, am1, size_t(m) * V * 4, size_t(m) * 4);
                        });
                    check("head logits", [lg contents], [lg1 contents], size_t(M) * V * 4);
                    check("head argmax", [am contents], [am1 contents], size_t(M) * 4);
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "test_qwen4_rowinv: %s\n", e.what());
            return 1;
        }
    }
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
