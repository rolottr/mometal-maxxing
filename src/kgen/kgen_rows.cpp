// Kernel generator templates, the multi-row GEMV and the MTP head's small kernels. See kgen_rows.hpp.
#include "kgen_rows.hpp"
#include "kgen_util.hpp"

namespace kgen {
using namespace kgen::util;

std::string gemv_rows(const std::string& name, uint32_t N, uint32_t K, uint32_t MR, const std::string& epi) {
    check(N % 8 == 0 && K % 32 == 0 && MR >= 1 && MR <= 16 && (epi == "store" || epi == "argmax"), "gemv_rows");
    std::string out;
    if (epi == "store") {
        out = R"K(    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MR; m++) {
        if (m < M) {
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 2u; rr++) {
                const float v = simd_sum(acc[m][rr]);
                if (lane == 0u) Y[(ulong)m * N + o0 + rr] = v;
            }
        }
    })K";
    } else {   // gemv1's argmax epilogue for each row
        out = R"K(    threadgroup float sv[MR][4];
    threadgroup uint si[MR][4];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MR; m++) {
        if (m < M) {
            float sg_best_v = -INFINITY;
            uint sg_best_i = 0u;
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 2u; rr++) {
                const float v = simd_sum(acc[m][rr]);
                if (lane == 0u) {
                    const uint o = o0 + rr;
                    if (p.add_residual == 0u) Y[(ulong)m * N + o] = v;
                    if (is_finite(v) && (v > sg_best_v || (v == sg_best_v && o < sg_best_i))) { sg_best_v = v; sg_best_i = o; }
                }
            }
            if (lane == 0u) { sv[m][sg] = sg_best_v; si[m][sg] = sg_best_i; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < MR && lane < M) {
        const uint m = lane;
        float bv = -INFINITY;
        uint bi = 0u;
        for (uint s = 0u; s < 4u; ++s) {
            const float v = sv[m][s]; const uint i = si[m][s];
            if (is_finite(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        parts[(ulong)m * (N / 8u) + tgid.x].val = bv;
        parts[(ulong)m * (N / 8u) + tgid.x].idx = bi;
    })K";
    }
    const std::string extra = (epi == "argmax") ? "device ArgmaxOut* parts [[buffer(5)]], constant QmmParams& p [[buffer(6)]], "
                                                : "constant QmmParams& p [[buffer(5)]], ";
    if (MR == 2u) {
        return F(R"K(kernel void $($const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], $
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint N = $u, K = $u, KW = K >> 3, KG = K >> 6, MR = 2u;
    const uint M = p.M;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3, g = wi >> 3;
        half4 xv0[8], xv1[8];
        float xs0 = 0.0f, xs1 = 0.0f;
        const device half4* xp0 = (const device half4*)(X + k0);
        const device half4* xp1 = (const device half4*)(X + (ulong)K + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; j++) {
            const half4 v0 = xp0[j]; xv0[j] = v0; xs0 += (float(v0.x) + float(v0.y)) + (float(v0.z) + float(v0.w));
            const half4 v1 = xp1[j]; xv1[j] = v1; xs1 += (float(v1.x) + float(v1.y)) + (float(v1.z) + float(v1.w));
        }
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; rr++) {
            const uint o = o0 + rr;
            const uint4 uq = ld_u32x4(W0, (ulong)o * KW + wi);
            const float sc = bf16f(ld_u16(S0, (ulong)o * KG + g)), bi = bf16f(ld_u16(B0, (ulong)o * KG + g));
            float d0, d1;
            dot32_m2(uq, xv0, xv1, d0, d1);
            acc[0][rr] = fma(sc, d0, fma(bi, xs0, acc[0][rr]));
            acc[1][rr] = fma(sc, d1, fma(bi, xs1, acc[1][rr]));
        }
    }
$
})K",
                 name, wargs(1), extra, N, K, out);
    }
    return F(R"K(kernel void $($const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], $
    uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint N = $u, K = $u, KW = K >> 3, KG = K >> 6, MR = $u;
    const uint M = p.M;
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    float acc[MR][2];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MR; m++) { acc[m][0] = 0.0f; acc[m][1] = 0.0f; }
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        const uint k0 = wi << 3, g = wi >> 3;
        uint4 uq[2];
        float sc[2], bi[2];
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < 2u; rr++) {
            const uint o = o0 + rr;
            const ulong w_row = (ulong)o * KW;
            uq[rr] = ld_u32x4(W0, w_row + wi);
            sc[rr] = bf16f(ld_u16(S0, (ulong)o * KG + g));
            bi[rr] = bf16f(ld_u16(B0, (ulong)o * KG + g));
        }
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MR; m++) {
            if (m < M) {
                half4 xv[8];
                float xs = 0.0f;
                const device half4* xp = (const device half4*)(X + (ulong)m * K + k0);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; j++) { const half4 v = xp[j]; xv[j] = v; xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w)); }
                #pragma clang loop unroll(full)
                for (uint rr = 0u; rr < 2u; rr++) acc[m][rr] = fma(sc[rr], dot32(uq[rr], xv), fma(bi[rr], xs, acc[m][rr]));
            }
        }
    }
$
})K",
             name, wargs(1), extra, N, K, MR, out);
}

std::string mtp_fuse(const std::string& name, uint32_t D, uint32_t HC) {
    check(D % 4 == 0 && HC >= 1, "mtp_fuse");
    return F(R"K(kernel void $(const device float4* FE [[buffer(0)]], const device float4* FH [[buffer(1)]], device float4* H [[buffer(2)]],
    constant uint& M [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    constexpr uint D4 = $u, HC = $u;
    const uint m = i / (HC * D4);
    if (m >= M) return;
    H[i] = FE[m * D4 + i % D4] + FH[i];
})K",
             name, D / 4, HC);
}

std::string embed_q4_rows(const std::string& name, uint32_t D, uint32_t V) {
    check(D % 64 == 0 && D / 8 <= 1024 && V > 0, "embed_q4_rows");
    return F(R"K(kernel void $(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device uint* ids [[buffer(3)]], device float* Y [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    constexpr uint D = $u, V = $u, KW = D / 8u, KG = D / 64u;
    const uint w = gid.x, r = gid.y;
    if (w >= KW) return;
    uint t = ids[r];
    if (t >= V) t = 0u;
    const device uchar* wp = W + ((ulong)t * KW + w) * 4u;
    const uint q = as_type<uint>(uchar4(*(const device packed_uchar4*)wp));
    const float sc = bf16f(ld_u16(S, (ulong)t * KG + (w >> 3))), bi = bf16f(ld_u16(B, (ulong)t * KG + (w >> 3)));
    device float* y = Y + (ulong)r * D + w * 8u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) y[j] = fma(sc, float((q >> (4u * j)) & 0xFu), bi);
})K",
             name, D, V);
}

std::string mtp_pick(const std::string& name, uint32_t HCD) {
    check(HCD > 0, "mtp_pick");
    return F(R"K(kernel void $(const device uint* drafts [[buffer(0)]], const device uint* am [[buffer(1)]], const device float* TH [[buffer(2)]],
    const device float* H [[buffer(3)]], device float* hlast [[buffer(4)]], device float* hpend [[buffer(5)]],
    device uint* n_out [[buffer(6)]], constant uint& k [[buffer(7)]], uint tid [[thread_position_in_threadgroup]]) {
    constexpr uint HCD = $u;
    threadgroup uint s_n;
    if (tid == 0u) {
        uint n = 0u;
        while (n < k && drafts[n] == am[n]) ++n;
        s_n = n;
        n_out[0] = n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong o = (ulong)s_n * HCD;
    for (uint i = tid; i < HCD; i += 1024u) {
        hlast[i] = TH[o + i];
        hpend[i] = H[o + i];
    }
})K",
             name, HCD);
}

}  // namespace kgen
