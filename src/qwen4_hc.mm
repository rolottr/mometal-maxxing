// Qwen4 hyper-connection residual (layers.py GatedResidual, _inject; model.py tile and hyper_connection_mixer).
// Kernels come from src/kgen_hc.cpp, compiled once in init() for the model's (D, HC, R).
//
// encode_mix / encode_final pick a path by M:
//   M <= small_max (default 4): per chunk of up to 4 rows, DOWNV (norm folded into the down GEMV; writes a, inject and
//     rinv) then UPV (up GEMV, sigmoid, combine). 2 dispatches per chunk.
//   row-invariant mode (set_row_invariant, speculative verify), 2..8 rows: the one-row DOWNV and UPV once per row (rows
//     side by side, one barrier between the two waves); each row gets the bits of a one-row call.
//   M > small_max: NORM (rinv, n half, inject), DOWN_MM (split-K for small grids, then REDUCE), UP_MM. 3 or 4
//     dispatches; 16-row tiles up to HcTune::mm_small_max rows.
// Scratch (owned here, reused by every call): a [max_rows, R] f32, rinv [max_rows, HC] f32, n [max_rows, HC * D] half,
// split-K partials f32 (4 MB at max_rows = 512 with the default tiles; ~13 MB of scratch in all).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4_parts.hpp"
#include "kgen_hc.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace q4m {

namespace {

id<MTLLibrary> hc_compile(id<MTLDevice> dev, const std::string& src) {
    MTLCompileOptions* opts = [MTLCompileOptions new];
    if (std::getenv("MOMETAL_STRICT_MATH") != nullptr) {
        opts.mathMode = MTLMathModeSafe;
    } else {
        opts.mathMode = MTLMathModeRelaxed;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    }
    opts.languageVersion = MTLLanguageVersion3_0;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
    if (lib == nil) throw std::runtime_error(std::string("kgen hyper-connection compile: ") + [[err localizedDescription] UTF8String]);
    return lib;
}

id<MTLComputePipelineState> hc_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (fn == nil) throw std::runtime_error("kgen: no kernel " + name);
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) throw std::runtime_error("kgen pipeline " + name);
    return pso;
}

int64_t numel(const mi::TensorView& t) { return t.numel(); }

}  // namespace

HcWeights load_hc(const mi::SafetensorsStore& st, const std::string& prefix) {
    HcWeights w;
    w.norm = st.get(prefix + ".hc_norm.weight");
    w.down = load_q4w(st, prefix + ".input_mix_weight_down");
    w.up = load_q4w(st, prefix + ".input_mix_weight_up");
    if (w.norm.dtype != mi::DType::BF16) throw std::runtime_error(prefix + ".hc_norm.weight: expected bf16");
    if (w.down.experts != 0 || w.up.experts != 0) throw std::runtime_error(prefix + ": expected 2-D mix weights");
    if (numel(w.norm) != static_cast<int64_t>(w.down.in) || w.up.out != w.down.in || w.up.in > w.down.out)
        throw std::runtime_error(prefix + ": hc_norm / input_mix_weight_down / input_mix_weight_up shapes disagree");
    return w;
}

struct HyperConn::Impl {
    Dims d;
    kgen::HcShape shape;
    kgen::HcTune tune;
    uint32_t small_max = kgen::HC_MAX_MR;
    bool row_inv = false;
    static constexpr uint32_t kRowInvMax = 8;
    id<MTLDevice> dev = nil;
    id<MTLComputePipelineState> pso[2][kgen::HC_COUNT] = {};   // [aligned]
    id<MTLBuffer> a = nil, rinv = nil, n = nil, part = nil, inj_dummy = nil;

    void dispatch(id<MTLComputeCommandEncoder> enc, int role, bool aligned, uint32_t M) const {
        const kgen::HcGrid g = kgen::hc_grid(role, shape, tune, M);
        [enc setComputePipelineState:pso[aligned ? 1 : 0][role]];
        [enc dispatchThreadgroups:MTLSizeMake(g.x, g.y, g.z) threadsPerThreadgroup:MTLSizeMake(g.threads, 1, 1)];
    }
    static void barrier(id<MTLComputeCommandEncoder> enc) {
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    static bool aligned(const Q4W& q) {
        // The aligned library reads weight words with up to 16-byte loads; scales and biases are always read byte-wise.
        return (q.w.offset % 16u) == 0u;
    }
    void check(const HcWeights& w, bool combine, uint32_t M) const {
        const uint32_t K = d.HC * d.D;
        if (M > d.max_rows) throw std::invalid_argument("HyperConn: M above Dims::max_rows");
        if (w.down.in != K || w.down.out != d.R + (combine ? d.HC : 0u) || w.up.in != d.R || w.up.out != K ||
            numel(w.norm) != static_cast<int64_t>(K) || w.norm.dtype != mi::DType::BF16)
            throw std::invalid_argument(combine ? "HyperConn::encode_mix: weight shapes do not match Dims"
                                                : "HyperConn::encode_final: weight shapes do not match Dims");
    }
    void mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id<MTLBuffer> h, id<MTLBuffer> x, id<MTLBuffer> inject,
             uint32_t M, bool combine) const {
        check(w, combine, M);
        if (M == 0) return;
        const uint32_t K = d.HC * d.D;
        const bool al_d = aligned(w.down), al_u = aligned(w.up);
        id<MTLBuffer> inj = combine ? inject : inj_dummy;
        if (row_inv && M >= 2u && M <= kRowInvMax) {
            const int down = combine ? kgen::HC_DOWNV_C1 : kgen::HC_DOWNV_F1;
            for (uint32_t m = 0; m < M; ++m) {
                [enc setBuffer:w.down.w.buffer offset:w.down.w.offset atIndex:0];
                [enc setBuffer:w.down.s.buffer offset:w.down.s.offset atIndex:1];
                [enc setBuffer:w.down.b.buffer offset:w.down.b.offset atIndex:2];
                [enc setBuffer:h offset:static_cast<NSUInteger>(m) * K * 4u atIndex:3];
                [enc setBuffer:w.norm.buffer offset:w.norm.offset atIndex:4];
                [enc setBuffer:a offset:static_cast<NSUInteger>(m) * d.R * 4u atIndex:5];
                [enc setBuffer:rinv offset:static_cast<NSUInteger>(m) * d.HC * 4u atIndex:6];
                [enc setBuffer:inj offset:combine ? static_cast<NSUInteger>(m) * d.HC * 4u : 0u atIndex:7];
                [enc setBytes:&d.eps length:sizeof(float) atIndex:8];
                dispatch(enc, down, al_d, 1u);
            }
            barrier(enc);
            for (uint32_t m = 0; m < M; ++m) {
                [enc setBuffer:w.up.w.buffer offset:w.up.w.offset atIndex:0];
                [enc setBuffer:w.up.s.buffer offset:w.up.s.offset atIndex:1];
                [enc setBuffer:w.up.b.buffer offset:w.up.b.offset atIndex:2];
                [enc setBuffer:a offset:static_cast<NSUInteger>(m) * d.R * 4u atIndex:3];
                [enc setBuffer:h offset:static_cast<NSUInteger>(m) * K * 4u atIndex:4];
                [enc setBuffer:w.norm.buffer offset:w.norm.offset atIndex:5];
                [enc setBuffer:rinv offset:static_cast<NSUInteger>(m) * d.HC * 4u atIndex:6];
                [enc setBuffer:x offset:static_cast<NSUInteger>(m) * d.D * 2u atIndex:7];
                dispatch(enc, kgen::HC_UPV1, al_u, 1u);
            }
            return;
        }
        if (M <= small_max) {
            for (uint32_t m0 = 0; m0 < M; m0 += kgen::HC_MAX_MR) {
                const uint32_t mr = std::min<uint32_t>(kgen::HC_MAX_MR, M - m0);
                const int down = (combine ? kgen::HC_DOWNV_C1 : kgen::HC_DOWNV_F1) + static_cast<int>(mr - 1);
                [enc setBuffer:w.down.w.buffer offset:w.down.w.offset atIndex:0];
                [enc setBuffer:w.down.s.buffer offset:w.down.s.offset atIndex:1];
                [enc setBuffer:w.down.b.buffer offset:w.down.b.offset atIndex:2];
                [enc setBuffer:h offset:static_cast<NSUInteger>(m0) * K * 4u atIndex:3];
                [enc setBuffer:w.norm.buffer offset:w.norm.offset atIndex:4];
                [enc setBuffer:a offset:0 atIndex:5];
                [enc setBuffer:rinv offset:0 atIndex:6];
                [enc setBuffer:inj offset:combine ? static_cast<NSUInteger>(m0) * d.HC * 4u : 0u atIndex:7];
                [enc setBytes:&d.eps length:sizeof(float) atIndex:8];
                dispatch(enc, down, al_d, mr);
                barrier(enc);
                [enc setBuffer:w.up.w.buffer offset:w.up.w.offset atIndex:0];
                [enc setBuffer:w.up.s.buffer offset:w.up.s.offset atIndex:1];
                [enc setBuffer:w.up.b.buffer offset:w.up.b.offset atIndex:2];
                [enc setBuffer:a offset:0 atIndex:3];
                [enc setBuffer:h offset:static_cast<NSUInteger>(m0) * K * 4u atIndex:4];
                [enc setBuffer:w.norm.buffer offset:w.norm.offset atIndex:5];
                [enc setBuffer:rinv offset:0 atIndex:6];
                [enc setBuffer:x offset:static_cast<NSUInteger>(m0) * d.D * 2u atIndex:7];
                dispatch(enc, kgen::HC_UPV1 + static_cast<int>(mr - 1), al_u, mr);
                if (m0 + mr < M) barrier(enc);   // the next chunk reuses a and rinv
            }
            return;
        }
        const bool small = kgen::hc_mm_small(tune, M);
        const uint32_t sk = kgen::hc_split_k(shape, tune, M);
        [enc setBuffer:h offset:0 atIndex:0];
        [enc setBuffer:w.norm.buffer offset:w.norm.offset atIndex:1];
        [enc setBuffer:w.down.w.buffer offset:w.down.w.offset atIndex:2];
        [enc setBuffer:w.down.s.buffer offset:w.down.s.offset atIndex:3];
        [enc setBuffer:w.down.b.buffer offset:w.down.b.offset atIndex:4];
        [enc setBuffer:n offset:0 atIndex:5];
        [enc setBuffer:rinv offset:0 atIndex:6];
        [enc setBuffer:inj offset:0 atIndex:7];
        [enc setBytes:&d.eps length:sizeof(float) atIndex:8];
        dispatch(enc, combine ? kgen::HC_NORM_C : kgen::HC_NORM_F, false, M);
        barrier(enc);
        [enc setBuffer:w.down.w.buffer offset:w.down.w.offset atIndex:0];
        [enc setBuffer:w.down.s.buffer offset:w.down.s.offset atIndex:1];
        [enc setBuffer:w.down.b.buffer offset:w.down.b.offset atIndex:2];
        [enc setBuffer:n offset:0 atIndex:3];
        [enc setBuffer:a offset:0 atIndex:4];
        [enc setBytes:&M length:sizeof(uint32_t) atIndex:5];
        [enc setBuffer:part offset:0 atIndex:6];
        dispatch(enc, small ? kgen::HC_DOWN_MM_S : kgen::HC_DOWN_MM_L, al_d, M);
        barrier(enc);
        if (sk > 1) {
            const uint32_t msk[2] = {M, sk};
            [enc setBuffer:part offset:0 atIndex:0];
            [enc setBuffer:a offset:0 atIndex:1];
            [enc setBytes:msk length:sizeof(msk) atIndex:2];
            dispatch(enc, kgen::HC_REDUCE, false, M);
            barrier(enc);
        }
        [enc setBuffer:w.up.w.buffer offset:w.up.w.offset atIndex:0];
        [enc setBuffer:w.up.s.buffer offset:w.up.s.offset atIndex:1];
        [enc setBuffer:w.up.b.buffer offset:w.up.b.offset atIndex:2];
        [enc setBuffer:a offset:0 atIndex:3];
        [enc setBuffer:h offset:0 atIndex:4];
        [enc setBuffer:w.norm.buffer offset:w.norm.offset atIndex:5];
        [enc setBuffer:rinv offset:0 atIndex:6];
        [enc setBuffer:x offset:0 atIndex:7];
        [enc setBytes:&M length:sizeof(uint32_t) atIndex:8];
        dispatch(enc, small ? kgen::HC_UP_MM_S : kgen::HC_UP_MM_L, al_u, M);
    }
};

HyperConn::HyperConn() : impl_(std::make_unique<Impl>()) {}
HyperConn::~HyperConn() = default;

void HyperConn::init(id<MTLDevice> dev, const Dims& d) {
    Impl& I = *impl_;
    I.d = d;
    I.dev = dev;
    I.shape = kgen::HcShape{d.D, d.HC, d.R};
    if (const char* e = std::getenv("MOMETAL_HC_SMALL_MAX")) I.small_max = static_cast<uint32_t>(std::strtoul(e, nullptr, 10));
    std::string why;
    if (!kgen::hc_supported(I.shape, I.tune, &why)) throw std::invalid_argument("HyperConn::init: " + why);
    @autoreleasepool {
        for (int al = 0; al < 2; ++al) {
            const kgen::Library lib = kgen::hc_library(I.shape, al == 1, I.tune);
            id<MTLLibrary> mlib = hc_compile(dev, lib.source);
            for (int r = 0; r < kgen::HC_COUNT; ++r) I.pso[al][r] = hc_pipeline(dev, mlib, lib.kernels[r]);
        }
    }
    for (int al = 0; al < 2; ++al)
        for (int r = 0; r < kgen::HC_COUNT; ++r) {
            const kgen::HcGrid g = kgen::hc_grid(r, I.shape, I.tune, 1);
            if ([I.pso[al][r] maxTotalThreadsPerThreadgroup] < g.threads)
                throw std::runtime_error("HyperConn::init: pipeline allows fewer threads per threadgroup than its dispatch");
        }
    const size_t rows = std::max<uint32_t>(d.max_rows, 1u);
    const MTLResourceOptions opt = MTLResourceStorageModePrivate;
    I.a = [dev newBufferWithLength:rows * d.R * sizeof(float) options:opt];
    I.rinv = [dev newBufferWithLength:rows * d.HC * sizeof(float) options:opt];
    I.n = [dev newBufferWithLength:rows * d.HC * d.D * 2u options:opt];
    size_t part_floats = 1;   // the largest split-K partial set over M = small_max + 1 .. max_rows
    for (uint32_t M = I.small_max + 1; M <= d.max_rows; ++M)
        part_floats = std::max<size_t>(part_floats, size_t(kgen::hc_split_k(I.shape, I.tune, M)) * M * d.R);
    I.part = [dev newBufferWithLength:part_floats * sizeof(float) options:opt];
    I.inj_dummy = [dev newBufferWithLength:16 options:opt];
    if (I.a == nil || I.rinv == nil || I.n == nil || I.part == nil || I.inj_dummy == nil) throw std::runtime_error("HyperConn::init: scratch allocation failed");
}

void HyperConn::encode_tile(id<MTLComputeCommandEncoder> enc, id e, id h, uint32_t M) {
    const Impl& I = *impl_;
    if (M == 0) return;
    if (M > I.d.max_rows) throw std::invalid_argument("HyperConn::encode_tile: M above Dims::max_rows");
    [enc setBuffer:(id<MTLBuffer>)e offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)h offset:0 atIndex:1];
    [enc setBytes:&M length:sizeof(uint32_t) atIndex:2];
    I.dispatch(enc, kgen::HC_TILE, false, M);
}

void HyperConn::encode_mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id x, id inject, uint32_t M) {
    impl_->mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, (id<MTLBuffer>)inject, M, true);
}

void HyperConn::encode_inject(id<MTLComputeCommandEncoder> enc, id h, id y, id inject, uint32_t M) {
    const Impl& I = *impl_;
    if (M == 0) return;
    if (M > I.d.max_rows) throw std::invalid_argument("HyperConn::encode_inject: M above Dims::max_rows");
    [enc setBuffer:(id<MTLBuffer>)h offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)y offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)inject offset:0 atIndex:2];
    [enc setBytes:&M length:sizeof(uint32_t) atIndex:3];
    I.dispatch(enc, kgen::HC_INJECT, false, M);
}

void HyperConn::encode_final(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id x, uint32_t M) {
    impl_->mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, nil, M, false);
}

void HyperConn::set_row_invariant(bool on) { impl_->row_inv = on; }

}  // namespace q4m
