#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include "ane_mlp.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <objc/message.h>
#include <pthread/qos.h>
#include <stdexcept>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>

namespace mi {

namespace {

constexpr OSType kOneComponent16Half = 0x4C303068; // 'L00h': one FP16 component

// Holds a retain on a CVPixelBufferRef. The no-copy MTLBuffer's deallocator captures it, so the
// IOSurface stays alive until Metal releases the buffer.
struct CvPbHolder {
    CVPixelBufferRef pb = nullptr;
    explicit CvPbHolder(CVPixelBufferRef p) : pb(p) {
        if (pb) CVPixelBufferRetain(pb);
    }
    ~CvPbHolder() {
        if (pb) {
            CVPixelBufferRelease(pb);
            pb = nullptr;
        }
    }
    CvPbHolder(const CvPbHolder&) = delete;
    CvPbHolder& operator=(const CvPbHolder&) = delete;
};

std::string ns_err_str(NSError* err, const char* fallback) {
    if (err) {
        const char* s = [[err localizedDescription] UTF8String];
        if (s && s[0] != '\0') return std::string(s);
    }
    return std::string(fallback);
}

std::string ns_ex_str(NSException* ex) {
    if (ex) {
        NSString* reason = ex.reason ?: ex.name;
        if (reason) {
            const char* s = [reason UTF8String];
            if (s && s[0] != '\0') return std::string(s);
        }
    }
    return "NSException";
}

bool is_h16_or_newer(const std::string& arch) {
    if (arch.size() < 3 || (arch[0] != 'h' && arch[0] != 'H')) return false;
    int gen = 0;
    size_t i = 1;
    bool any = false;
    while (i < arch.size() && std::isdigit(static_cast<unsigned char>(arch[i]))) {
        gen = gen * 10 + (arch[i] - '0');
        any = true;
        ++i;
        if (gen > 999) return false;
    }
    return any && gen >= 16;
}

// Checks that CoreML wrote the output into dst_pb, as MLPredictionOptions.outputBackings requested.
// If CoreML returned a separate MLMultiArray, copies its FP16 data into dst_pb row by row with both
// row strides, or returns false with err_out if the layout is incompatible.
bool verify_or_copy_output_backing(id<MLFeatureProvider> res,
                                   NSString* out_name,
                                   CVPixelBufferRef dst_pb,
                                   int seq_rows, int channels, bool conv4d,
                                   std::string& err_out) {
    if (!res) {
        err_out = "nil prediction result";
        return false;
    }
    if (!out_name || !dst_pb) {
        err_out = "missing output feature name or destination pixel buffer";
        return false;
    }
    MLFeatureValue* fv = [res featureValueForName:out_name];
    MLMultiArray* arr = fv ? fv.multiArrayValue : nil;
    if (!arr) {
        err_out = "prediction output missing MLMultiArray for '" +
                  std::string([out_name UTF8String] ?: "?") + "'";
        return false;
    }
    CVPixelBufferRef res_pb = arr.pixelBuffer;
    if (res_pb == dst_pb) {
        return true; // CoreML wrote into dst_pb
    }
    if (res_pb != nullptr) {
        IOSurfaceRef s_res = CVPixelBufferGetIOSurface(res_pb);
        IOSurfaceRef s_dst = CVPixelBufferGetIOSurface(dst_pb);
        if (s_res != nullptr && s_dst != nullptr && IOSurfaceGetID(s_res) == IOSurfaceGetID(s_dst)) {
            return true; // a different CVPixelBuffer over the same IOSurface
        }
    }

    // CoreML ignored outputBackings and returned its own MLMultiArray.
    static std::atomic<bool> warned_fallback{false};
    if (!warned_fallback.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[ane-mlp] Warning: CoreML declined zero-copy outputBackings; falling back to strided FP16 copy into IOSurface\n");
    }

    if (arr.dataType != MLMultiArrayDataTypeFloat16) {
        err_out = "CoreML declined outputBackings with non-FP16 MLMultiArray (dataType=" +
                  std::to_string(static_cast<long>(arr.dataType)) + ")";
        return false;
    }

    const int width  = conv4d ? seq_rows : channels;
    const int height = conv4d ? channels : seq_rows;
    NSArray<NSNumber*>* shape = arr.shape;
    NSArray<NSNumber*>* strides = arr.strides;
    int64_t src_row_stride = 0;
    int64_t src_col_stride = 0;

    if (conv4d) {
        if (shape.count == 4 && strides.count == 4 &&
            shape[0].longLongValue == 1 && shape[1].longLongValue == channels &&
            shape[2].longLongValue == 1 && shape[3].longLongValue == seq_rows) {
            src_row_stride = strides[1].longLongValue;
            src_col_stride = strides[3].longLongValue;
        } else if (shape.count == 2 && strides.count == 2 &&
                   shape[0].longLongValue == channels && shape[1].longLongValue == seq_rows) {
            src_row_stride = strides[0].longLongValue;
            src_col_stride = strides[1].longLongValue;
        } else {
            err_out = "CoreML fallback output shape mismatch for conv4d";
            return false;
        }
    } else {
        if (shape.count == 2 && strides.count == 2 &&
            shape[0].longLongValue == seq_rows && shape[1].longLongValue == channels) {
            src_row_stride = strides[0].longLongValue;
            src_col_stride = strides[1].longLongValue;
        } else {
            err_out = "CoreML fallback output shape mismatch for linear2d";
            return false;
        }
    }

    if (src_col_stride != 1 || src_row_stride < width) {
        err_out = "CoreML fallback output has unsupported non-contiguous strides";
        return false;
    }

    const CVReturn lock_st = CVPixelBufferLockBaseAddress(dst_pb, 0);
    if (lock_st != kCVReturnSuccess) {
        err_out = "CVPixelBufferLockBaseAddress failed during outputBackings fallback copy (status=" +
                  std::to_string(lock_st) + ")";
        return false;
    }
    __block bool copy_ok = false;
    @try {
        uint8_t* dst_base = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(dst_pb));
        const size_t dst_bpr = CVPixelBufferGetBytesPerRow(dst_pb);
        const size_t row_bytes = static_cast<size_t>(width) * sizeof(uint16_t);
        if (!dst_base || dst_bpr < row_bytes) {
            err_out = "invalid destination IOSurface base/stride during outputBackings fallback copy";
            return false;
        }

        const size_t need_src_bytes =
            (static_cast<size_t>(height - 1) * static_cast<size_t>(src_row_stride) + static_cast<size_t>(width)) *
            sizeof(uint16_t);
        [arr getBytesWithHandler:^(const void* bytes, NSInteger size) {
            if (!bytes || size < 0 || static_cast<size_t>(size) < need_src_bytes) return;
            const uint8_t* src_base = static_cast<const uint8_t*>(bytes);
            const size_t src_bpr = static_cast<size_t>(src_row_stride) * sizeof(uint16_t);
            for (int r = 0; r < height; ++r) {
                std::memcpy(dst_base + static_cast<size_t>(r) * dst_bpr,
                            src_base + static_cast<size_t>(r) * src_bpr,
                            row_bytes);
            }
            copy_ok = true;
        }];
    } @finally {
        CVPixelBufferUnlockBaseAddress(dst_pb, 0);
    }

    if (!copy_ok) {
        err_out = "CoreML fallback MLMultiArray buffer smaller than expected";
        return false;
    }
    return true;
}

// Minimal .npy loader for 1D float16 / float32 vectors (pieces_inv1_<tag>_L<L>.npy)
bool load_npy_f32(const std::string& path, std::vector<float>& out, size_t max_elems = (1u << 20)) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char magic[6];
    ifs.read(magic, 6);
    if (!ifs || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    uint8_t ver[2];
    ifs.read(reinterpret_cast<char*>(ver), 2);
    if (!ifs) return false;
    uint32_t hdr_len = 0;
    if (ver[0] == 1) {
        uint16_t l16 = 0;
        ifs.read(reinterpret_cast<char*>(&l16), 2);
        hdr_len = l16;
    } else if (ver[0] == 2 || ver[0] == 3) {
        ifs.read(reinterpret_cast<char*>(&hdr_len), 4);
    } else {
        return false;
    }
    if (!ifs || hdr_len > (1u << 20)) return false;
    std::string hdr(hdr_len, '\0');
    ifs.read(hdr.data(), hdr_len);
    if (!ifs) return false;

    bool is_f16 = (hdr.find("<f2") != std::string::npos || hdr.find("|f2") != std::string::npos);
    bool is_f32 = (hdr.find("<f4") != std::string::npos || hdr.find("|f4") != std::string::npos);
    if (!is_f16 && !is_f32) return false;

    auto cur = ifs.tellg();
    ifs.seekg(0, std::ios::end);
    auto end = ifs.tellg();
    if (cur < 0 || end < cur) return false;
    size_t rem = static_cast<size_t>(end - cur);
    ifs.seekg(cur, std::ios::beg);

    if (is_f32) {
        if ((rem % sizeof(float)) != 0) return false;
        size_t n = rem / sizeof(float);
        if (n > max_elems) return false;
        out.resize(n);
        ifs.read(reinterpret_cast<char*>(out.data()), n * sizeof(float));
        return ifs.good();
    } else {
        if ((rem % sizeof(uint16_t)) != 0) return false;
        size_t n = rem / sizeof(uint16_t);
        if (n > max_elems) return false;
        std::vector<uint16_t> raw(n);
        ifs.read(reinterpret_cast<char*>(raw.data()), n * sizeof(uint16_t));
        if (!ifs) return false;
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            __fp16 h;
            std::memcpy(&h, &raw[i], sizeof(uint16_t));
            out[i] = static_cast<float>(h);
        }
        return true;
    }
}

std::string detect_tag(const std::string& dir, const std::string& ane_arch, int& out_pieces) {
    namespace fs = std::filesystem;
    // Prefer hf4 only when the chip is identified as M4 or newer (h16+). On M1 to M3 (h13 to h15) or an
    // unknown chip, prefer the palettized formats (nf4, lut4): there hf4 weights are promoted to INT8,
    // which doubles their size.
    const bool prefer_lut4 = !is_h16_or_newer(ane_arch);
    const char* cands_m4[] = {"hf4", "nf4", "lut4"};
    const char* cands_m1[] = {"nf4", "lut4", "hf4"};
    const char* const* cands = prefer_lut4 ? cands_m1 : cands_m4;
    for (int i = 0; i < 3; ++i) {
        const char* t = cands[i];
        std::string p0 = dir + "/L0_mlp_p0_" + t + ".mlmodelc";
        if (fs::is_directory(p0)) {
            std::string p1 = dir + "/L0_mlp_p1_" + t + ".mlmodelc";
            out_pieces = fs::is_directory(p1) ? 2 : 1;
            return t;
        }
    }
    // Otherwise take any L0_mlp_p0_*.mlmodelc in the directory.
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        std::error_code ec_d;
        if (!e.is_directory(ec_d) || ec_d) continue;
        std::string name = e.path().filename().string();
        const std::string pfx = "L0_mlp_p0_";
        const std::string sfx = ".mlmodelc";
        if (name.size() > pfx.size() + sfx.size() &&
            name.compare(0, pfx.size(), pfx) == 0 &&
            name.compare(name.size() - sfx.size(), sfx.size(), sfx) == 0) {
            std::string t = name.substr(pfx.size(), name.size() - pfx.size() - sfx.size());
            std::string p1 = dir + "/L0_mlp_p1_" + t + ".mlmodelc";
            out_pieces = fs::is_directory(p1) ? 2 : 1;
            return t;
        }
    }
    return "";
}

void detect_mil_layout(const std::string& mlmodelc_dir, int& out_rows, bool& out_conv4d) {
    out_rows = 256;
    out_conv4d = false;
    std::ifstream ifs(mlmodelc_dir + "/model.mil", std::ios::binary);
    if (!ifs) return;
    std::string head(4096, '\0');
    ifs.read(head.data(), static_cast<std::streamsize>(head.size()));
    head.resize(static_cast<size_t>(ifs.gcount()));
    size_t fm = head.find("func main<");
    if (fm == std::string::npos) return;
    size_t tp = head.find("tensor<fp16, [", fm);
    if (tp == std::string::npos) return;
    size_t p = tp + 14u;
    size_t rb = head.find(']', p);
    if (rb == std::string::npos) return;
    std::vector<int> dims;
    while (p < rb) {
        while (p < rb && (head[p] == ' ' || head[p] == ',')) ++p;
        if (p >= rb) break;
        int val = 0;
        bool any = false;
        while (p < rb && head[p] >= '0' && head[p] <= '9') {
            val = val * 10 + (head[p] - '0');
            any = true;
            ++p;
            if (val > 1000000) return;
        }
        if (!any) return;
        dims.push_back(val);
    }
    if (dims.size() == 4 && dims[0] == 1 && dims[2] == 1 &&
        dims[3] > 0 && dims[3] <= 512 && (dims[3] % 16) == 0) {
        out_conv4d = true;
        out_rows = dims[3];
    } else if (dims.size() == 2 &&
               dims[0] > 0 && dims[0] <= 512 && (dims[0] % 16) == 0) {
        out_conv4d = false;
        out_rows = dims[0];
    }
}

} // namespace

std::string AneMlpEngine::detect_ane_arch() {
    static const std::string cached = []() -> std::string {
        std::string arch;
        @autoreleasepool {
            void* handle = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_LAZY);
            if (handle) {
                Class cls = NSClassFromString(@"_ANEDeviceInfo");
                SEL sel = NSSelectorFromString(@"aneArchitectureType");
                if (cls && [cls respondsToSelector:sel]) {
                    using Fn = NSString* (*)(id, SEL);
                    NSString* ns_arch = reinterpret_cast<Fn>(objc_msgSend)(cls, sel);
                    if (ns_arch && [ns_arch isKindOfClass:[NSString class]]) {
                        const char* utf8 = [ns_arch UTF8String];
                        if (utf8 && utf8[0] != '\0') {
                            arch = utf8;
                        }
                    }
                }
            }
        }
        if (!arch.empty()) return arch;

        // Fall back to the public sysctl brand string when the private _ANEDeviceInfo class gives no answer.
        char brand[128] = {};
        size_t bsz = sizeof(brand);
        if (sysctlbyname("machdep.cpu.brand_string", brand, &bsz, nullptr, 0) == 0 && bsz > 0) {
            std::string lo(brand);
            for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (lo.find("apple m1") != std::string::npos) return "h13";
            if (lo.find("apple m2") != std::string::npos) return "h14";
            if (lo.find("apple m3") != std::string::npos) return "h15";
            if (lo.find("apple m4") != std::string::npos) return "h16";
            if (lo.find("apple m5") != std::string::npos) return "h17";
        }
        return "";
    }();
    return cached;
}

AneMlpEngine::IoSurfaceBinding AneMlpEngine::create_iosurface_io(int seq_rows, int channels, bool conv4d) {
    IoSurfaceBinding b{};
    // 2D linear: [seq_rows, channels] -> width=channels, height=seq_rows (texture coord (ch, tok))
    // 4D conv1x1: [1, channels, 1, seq_rows] -> width=seq_rows, height=channels (texture coord (tok, ch))
    const int width  = conv4d ? seq_rows : channels;
    const int height = conv4d ? channels : seq_rows;
    CVPixelBufferRef pb = nullptr;
    NSDictionary* attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey  : @YES
    };
    CVReturn st = CVPixelBufferCreate(
        kCFAllocatorDefault,
        static_cast<size_t>(width),
        static_cast<size_t>(height),
        kOneComponent16Half,
        (__bridge CFDictionaryRef)attrs,
        &pb
    );
    if (st != kCVReturnSuccess || !pb) {
        throw std::runtime_error("CVPixelBufferCreate failed for ANE IOSurface (status=" + std::to_string(st) + ")");
    }
    struct PbReleaseGuard {
        CVPixelBufferRef ref = nullptr;
        ~PbReleaseGuard() { if (ref) CVPixelBufferRelease(ref); }
    } pb_guard{pb};
    b.pixel_buffer = pb;

    // Zero the IOSurface once under the CVPixelBuffer lock and record its base address and row stride.
    CVReturn lock_st = CVPixelBufferLockBaseAddress(pb, 0);
    if (lock_st != kCVReturnSuccess) {
        throw std::runtime_error("CVPixelBufferLockBaseAddress failed (status=" + std::to_string(lock_st) + ")");
    }
    void* pb_base = CVPixelBufferGetBaseAddress(pb);
    const size_t pb_bpr = CVPixelBufferGetBytesPerRow(pb);
    IOSurfaceRef surf = CVPixelBufferGetIOSurface(pb);
    void* sf_base = surf ? IOSurfaceGetBaseAddress(surf) : nullptr;
    if (!pb_base || pb_bpr < static_cast<size_t>(width) * sizeof(uint16_t)) {
        CVPixelBufferUnlockBaseAddress(pb, 0);
        throw std::runtime_error("CVPixelBufferGetBaseAddress/BytesPerRow invalid");
    }
    std::memset(pb_base, 0, pb_bpr * static_cast<size_t>(height));
    CVPixelBufferUnlockBaseAddress(pb, 0);

    // MLMultiArray over the same CVPixelBuffer.
    NSArray<NSNumber*>* shape = conv4d
        ? @[@1, @(channels), @1, @(seq_rows)]
        : @[@(seq_rows), @(channels)];
    b.multi_array = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:shape];
    if (!b.multi_array) {
        throw std::runtime_error("MLMultiArray initWithPixelBuffer failed");
    }

    // MTLTexture over the same IOSurface, for the paths that do not use the MTLBuffer.
    if (!surf) {
        throw std::runtime_error("CVPixelBufferGetIOSurface returned null");
    }
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                  width:static_cast<NSUInteger>(width)
                                                                                 height:static_cast<NSUInteger>(height)
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> tex = [(id<MTLDevice>)ctx_.device() newTextureWithDescriptor:td iosurface:surf plane:0];
    if (!tex) {
        throw std::runtime_error("newTextureWithDescriptor:iosurface: failed");
    }
    b.mtl_texture = tex;

    // No-copy MTLBuffer over IOSurfaceGetBaseAddress. Requires a single plane (plane_cnt <= 1; non-planar 'L00h'
    // reports 0), the base and row stride of the CVPixelBuffer, and a page-aligned base. The length is
    // IOSurfaceGetAllocSize rounded up to a page. The deallocator releases the CVPixelBuffer.
    const size_t plane_cnt = IOSurfaceGetPlaneCount(surf);
    const size_t sf_bpr    = IOSurfaceGetBytesPerRow(surf);
    const size_t alloc_sz  = IOSurfaceGetAllocSize(surf);
    const size_t page_sz   = static_cast<size_t>(getpagesize());
    const size_t min_bytes = sf_bpr * static_cast<size_t>(height);
    b.bytes_per_row        = sf_bpr;

    if (plane_cnt <= 1u &&
        sf_base != nullptr && sf_base == pb_base &&
        sf_bpr == pb_bpr &&
        sf_bpr >= static_cast<size_t>(width) * sizeof(uint16_t) &&
        (sf_bpr % sizeof(uint16_t)) == 0u &&
        alloc_sz >= min_bytes &&
        page_sz > 0u &&
        (reinterpret_cast<uintptr_t>(sf_base) % page_sz) == 0u &&
        alloc_sz <= std::numeric_limits<size_t>::max() - (page_sz - 1u)) {
        const size_t aligned_sz = ((alloc_sz + page_sz - 1u) / page_sz) * page_sz;
        auto pb_holder = std::make_shared<CvPbHolder>(pb);
        __block std::shared_ptr<CvPbHolder> block_holder = pb_holder;
        id<MTLBuffer> mbuf = [(id<MTLDevice>)ctx_.device()
            newBufferWithBytesNoCopy:sf_base
                              length:aligned_sz
                             options:MTLResourceStorageModeShared
                         deallocator:^(void*, NSUInteger) {
                             block_holder.reset();
                         }];
        if (mbuf) {
            b.mtl_buffer = mbuf;
            b.buffer_bytes = aligned_sz;
        }
    }
    pb_guard.ref = nullptr;
    return b;
}

void AneMlpEngine::destroy_iosurface_io(IoSurfaceBinding& b) {
    b.mtl_buffer = nil;
    b.mtl_texture = nil;
    b.multi_array = nil;
    b.bytes_per_row = 0;
    b.buffer_bytes = 0;
    if (b.pixel_buffer) {
        CVPixelBufferRelease(static_cast<CVPixelBufferRef>(b.pixel_buffer));
        b.pixel_buffer = nullptr;
    }
}

void AneMlpEngine::cleanup_iosurfaces() noexcept {
    for (int s = 0; s < MAX_SLOTS; ++s) {
        for (int sub = 0; sub < MAX_SUBS; ++sub) {
            destroy_iosurface_io(in_io_[s][sub]);
            for (int k = 0; k < MAX_PIECES; ++k) {
                destroy_iosurface_io(out_io_[s][sub][k]);
            }
        }
    }
}

AneMlpEngine::AneMlpEngine(MetalContext& ctx, const std::string& models_dir, int num_layers,
                           int hidden_width, const std::string& tag, bool defer_warmup,
                           int max_half_tokens)
    : ctx_(ctx), num_layers_(num_layers), hidden_width_(hidden_width),
      packed_width_(((hidden_width + 64) / 64) * 64),
      ane_arch_(detect_ane_arch()) {
    auto t0 = std::chrono::steady_clock::now();

    if (num_layers_ <= 0 || hidden_width_ <= 0) {
        throw std::invalid_argument("AneMlpEngine requires positive num_layers and hidden_width");
    }

    dispatch_queue_attr_t qattr = dispatch_queue_attr_make_with_qos_class(
        DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INTERACTIVE, 0);
    event_queue_ = dispatch_queue_create("com.mometal.ane.event", qattr);
    event_listener_ = [[MTLSharedEventListener alloc] initWithDispatchQueue:(dispatch_queue_t)event_queue_];

    for (int s = 0; s < MAX_SLOTS; ++s) {
        grp_[s] = dispatch_group_create();
        shared_ev_[s] = [(id<MTLDevice>)ctx_.device() newSharedEvent];
        slot_rem_[s].store(0, std::memory_order_relaxed);
        slot_cancelled_[s].store(false, std::memory_order_relaxed);
    }

    if (!std::filesystem::is_directory(models_dir)) {
        throw std::runtime_error("ANE models directory not found: " + models_dir);
    }

    if (tag == "auto" || tag.empty()) {
        tag_ = detect_tag(models_dir, ane_arch_, num_pieces_);
    } else {
        tag_ = tag;
        std::string p1 = models_dir + "/L0_mlp_p1_" + tag_ + ".mlmodelc";
        num_pieces_ = std::filesystem::is_directory(p1) ? 2 : 1;
    }
    if (tag_.empty()) {
        throw std::runtime_error("No L0_mlp_p0_*.mlmodelc found in " + models_dir);
    }

    // Read the rows per dispatch and the layout (4D conv1x1 or 2D linear) from the L0 model.mil.
    detect_mil_layout(models_dir + "/L0_mlp_p0_" + tag_ + ".mlmodelc", block_rows_, is_conv4d_);
    const int max_subs = std::clamp(1024 / std::max(1, block_rows_), 1, MAX_SUBS);
    const int want_half = std::max(max_half_tokens, block_rows_);
    active_subs_ = std::clamp((want_half + block_rows_ - 1) / std::max(1, block_rows_), 1, max_subs);

    // Create the IOSurface IO bindings: 2 halves x active_subs_ sub-blocks.
    try {
        for (int s = 0; s < MAX_SLOTS; ++s) {
            for (int sub = 0; sub < active_subs_; ++sub) {
                in_io_[s][sub] = create_iosurface_io(block_rows_, packed_width_, is_conv4d_);
                for (int k = 0; k < num_pieces_; ++k) {
                    out_io_[s][sub][k] = create_iosurface_io(block_rows_, hidden_width_, is_conv4d_);
                }
            }
        }

        layers_.resize(static_cast<size_t>(num_layers_));

        // Load the CoreML models of all layers on up to 8 threads.
        std::atomic<int> next_layer{0};
        std::mutex err_mtx;
        std::string load_err;
        const int n_threads = std::min(8, num_layers_);

        auto loader = [&]() {
            @autoreleasepool {
                MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
                cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;

                while (true) {
                    int L = next_layer.fetch_add(1);
                    if (L >= num_layers_) break;
                    {
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (!load_err.empty()) break;
                    }

                    @autoreleasepool {
                        try {
                            @try {
                                LayerData& ld = layers_[L];

                                // The inv1 SmoothQuant file is optional, but a corrupt or mismatched one is an error.
                                std::string inv1_path = models_dir + "/pieces_inv1_" + tag_ + "_L" + std::to_string(L) + ".npy";
                                std::error_code ec_inv;
                                if (std::filesystem::exists(inv1_path, ec_inv) && !ec_inv) {
                                    std::vector<float> inv1_vec;
                                    if (!load_npy_f32(inv1_path, inv1_vec, static_cast<size_t>(hidden_width_)) ||
                                        static_cast<int>(inv1_vec.size()) != hidden_width_) {
                                        std::lock_guard<std::mutex> lk(err_mtx);
                                        if (load_err.empty()) {
                                            load_err = "Corrupt or mismatched inv1 SmoothQuant file: " + inv1_path;
                                        }
                                        return;
                                    }
                                    bool all_ones = true;
                                    for (float v : inv1_vec) {
                                        if (!std::isfinite(v)) {
                                            std::lock_guard<std::mutex> lk(err_mtx);
                                            if (load_err.empty()) {
                                                load_err = "Non-finite value in inv1 SmoothQuant file: " + inv1_path;
                                            }
                                            return;
                                        }
                                        if (std::fabs(v - 1.0f) > 1e-5f) all_ones = false;
                                    }
                                    if (!all_ones) {
                                        id<MTLBuffer> buf = ctx_.alloc_shared(inv1_vec.size() * sizeof(float));
                                        std::memcpy([buf contents], inv1_vec.data(), inv1_vec.size() * sizeof(float));
                                        ld.inv1_buf = buf;
                                    }
                                }

                                for (int k = 0; k < num_pieces_; ++k) {
                                    std::string path = models_dir + "/L" + std::to_string(L) + "_mlp_p" +
                                                       std::to_string(k) + "_" + tag_ + ".mlmodelc";
                                    NSString* ns_path = [[NSString alloc] initWithBytes:path.data()
                                                                                 length:path.size()
                                                                               encoding:NSUTF8StringEncoding];
                                    if (!ns_path) {
                                        std::lock_guard<std::mutex> lk(err_mtx);
                                        if (load_err.empty()) {
                                            load_err = "Invalid UTF-8 path for ANE model: " + path;
                                        }
                                        return;
                                    }
                                    NSURL* url = [NSURL fileURLWithPath:ns_path];
                                    NSError* err = nil;
                                    MLModel* m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
                                    if (!m) {
                                        std::lock_guard<std::mutex> lk(err_mtx);
                                        if (load_err.empty()) {
                                            load_err = "Failed loading " + path + ": " + ns_err_str(err, "unknown error");
                                        }
                                        return;
                                    }
                                    ld.models[k] = m;

                                    MLModelDescription* desc = m.modelDescription;
                                    NSString* iname = desc.inputDescriptionsByName.allKeys.firstObject;
                                    NSString* oname = desc.outputDescriptionsByName.allKeys.firstObject;
                                    if (!iname || !oname) {
                                        std::lock_guard<std::mutex> lk(err_mtx);
                                        if (load_err.empty()) {
                                            load_err = "Malformed ANE model (missing input/output description): " + path;
                                        }
                                        return;
                                    }

                                    // Create the provider and outputBackings options of every (slot, sub) pair once.
                                    for (int s = 0; s < MAX_SLOTS; ++s) {
                                        for (int sub = 0; sub < active_subs_; ++sub) {
                                            MLFeatureValue* fv = [MLFeatureValue featureValueWithMultiArray:(MLMultiArray*)in_io_[s][sub].multi_array];
                                            NSError* perr = nil;
                                            MLDictionaryFeatureProvider* prov = fv
                                                ? [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{iname : fv} error:&perr]
                                                : nil;
                                            if (!fv || !prov) {
                                                std::lock_guard<std::mutex> lk(err_mtx);
                                                if (load_err.empty()) {
                                                    load_err = "Failed creating CoreML feature provider for " + path + ": " +
                                                               ns_err_str(perr, "nil provider");
                                                }
                                                return;
                                            }
                                            MLPredictionOptions* opts = [[MLPredictionOptions alloc] init];
                                            opts.outputBackings = @{oname : (MLMultiArray*)out_io_[s][sub][k].multi_array};
                                            ld.calls[s][sub].pieces[k] = PieceCall{m, prov, opts, oname};
                                        }
                                    }
                                }
                            } @catch (NSException* ex) {
                                std::lock_guard<std::mutex> lk(err_mtx);
                                if (load_err.empty()) {
                                    load_err = "Objective-C exception loading ANE layer L" + std::to_string(L) +
                                               ": " + ns_ex_str(ex);
                                }
                                return;
                            }
                        } catch (const std::exception& e) {
                            std::lock_guard<std::mutex> lk(err_mtx);
                            if (load_err.empty()) {
                                load_err = "Failed loading ANE layer L" + std::to_string(L) + ": " + e.what();
                            }
                            return;
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_mtx);
                            if (load_err.empty()) {
                                load_err = "Unknown exception loading ANE layer L" + std::to_string(L);
                            }
                            return;
                        }
                    }
                }
            }
        };

        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_threads));
        struct JoinGuard {
            std::vector<std::thread>& ts;
            ~JoinGuard() {
                for (auto& th : ts) {
                    if (th.joinable()) th.join();
                }
            }
        } jg{threads};
        for (int t = 0; t < n_threads; ++t) threads.emplace_back(loader);
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }

        if (!load_err.empty()) {
            throw std::runtime_error(load_err);
        }

        ready_ = true;

        if (!defer_warmup) {
            start_warmup_async();
            wait_warmup();
        }
    } catch (...) {
        ready_ = false;
        cancel_and_drain_slots();
        @autoreleasepool {
            event_listener_ = nil;
            event_queue_ = nil;
            for (int s = 0; s < MAX_SLOTS; ++s) {
                shared_ev_[s] = nil;
                grp_[s] = nil;
            }
            layers_.clear();
            cleanup_iosurfaces();
        }
        throw;
    }

    auto t1 = std::chrono::steady_clock::now();
    load_time_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

AneMlpEngine::~AneMlpEngine() {
    cancel_and_drain_slots();
    @autoreleasepool {
        event_listener_ = nil;
        event_queue_ = nil;
        for (int s = 0; s < MAX_SLOTS; ++s) {
            shared_ev_[s] = nil;
            grp_[s] = nil;
        }
        layers_.clear();
        cleanup_iosurfaces();
    }
}

void AneMlpEngine::run_warmup_4deep() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    std::string werr;
    std::mutex wmtx;
    try {
    std::string* werr_p = &werr;
    std::mutex* wmtx_p = &wmtx;
    const int br = block_rows_;
    const int hw = hidden_width_;
    const bool c4d = is_conv4d_;

    // Up to 4 predictions in flight. Each lane has its own (slot, sub) IOSurfaces and waits for its previous
    // call, so no two concurrent calls share a surface.
    @autoreleasepool {
        const int n_lanes = std::min(4, MAX_SLOTS * std::max(1, active_subs_));
        dispatch_group_t lane_grp[4];
        std::atomic<bool> lane_piece_left[4][MAX_PIECES];
        for (int i = 0; i < n_lanes; ++i) {
            lane_grp[i] = dispatch_group_create();
            for (int k = 0; k < MAX_PIECES; ++k) {
                lane_piece_left[i][k].store(true, std::memory_order_relaxed);
            }
        }

        for (int L = 0; L < num_layers_; ++L) {
            int lane = L % n_lanes;
            int s = lane % MAX_SLOTS;
            int sub = (lane / MAX_SLOTS) % active_subs_;
            dispatch_group_wait(lane_grp[lane], DISPATCH_TIME_FOREVER);
            {
                std::lock_guard<std::mutex> lk(wmtx);
                if (!werr.empty()) break;
            }
            dispatch_group_t grp = lane_grp[lane];
            for (int k = 0; k < num_pieces_; ++k) {
                lane_piece_left[lane][k].store(false, std::memory_order_release);
                dispatch_group_enter(grp);
            }
            for (int k = 0; k < num_pieces_; ++k) {
                const PieceCall& pc = layers_[L].calls[s][sub].pieces[k];
                std::atomic<bool>* lp = &lane_piece_left[lane][k];
                NSString* out_name = (NSString*)pc.out_name;
                CVPixelBufferRef dst_pb = static_cast<CVPixelBufferRef>(out_io_[s][sub][k].pixel_buffer);
                if (!pc.model || !pc.provider || !pc.options) {
                    if (!lp->exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lk(*wmtx_p);
                        if (werr_p->empty()) {
                            *werr_p = "ANE warmup nil model/provider on L" + std::to_string(L);
                        }
                        dispatch_group_leave(grp);
                    }
                    continue;
                }
                @try {
                    [(MLModel*)pc.model predictionFromFeatures:pc.provider options:pc.options
                        completionHandler:^(id<MLFeatureProvider> res, NSError* err) {
                            if (!lp->exchange(true, std::memory_order_acq_rel)) {
                                @try {
                                    if (!res) {
                                        std::lock_guard<std::mutex> lk(*wmtx_p);
                                        if (werr_p->empty()) {
                                            *werr_p = "ANE warmup prediction failed on L" + std::to_string(L) + ": " +
                                                      ns_err_str(err, "unknown");
                                        }
                                    } else {
                                        std::string ob_err;
                                        if (!verify_or_copy_output_backing(res, out_name, dst_pb, br, hw, c4d, ob_err)) {
                                            std::lock_guard<std::mutex> lk(*wmtx_p);
                                            if (werr_p->empty()) {
                                                *werr_p = "ANE warmup outputBackings error on L" + std::to_string(L) + ": " + ob_err;
                                            }
                                        }
                                    }
                                } @catch (NSException* cb_ex) {
                                    std::lock_guard<std::mutex> lk(*wmtx_p);
                                    if (werr_p->empty()) {
                                        *werr_p = "ANE warmup callback exception on L" + std::to_string(L) + ": " + ns_ex_str(cb_ex);
                                    }
                                } @finally {
                                    dispatch_group_leave(grp);
                                }
                            }
                        }];
                } @catch (NSException* ex) {
                    if (!lp->exchange(true, std::memory_order_acq_rel)) {
                        {
                            std::lock_guard<std::mutex> lk(*wmtx_p);
                            if (werr_p->empty()) {
                                *werr_p = "ANE warmup exception on L" + std::to_string(L) + ": " + ns_ex_str(ex);
                            }
                        }
                        dispatch_group_leave(grp);
                    }
                }
            }
        }
        for (int i = 0; i < n_lanes; ++i) {
            dispatch_group_wait(lane_grp[i], DISPATCH_TIME_FOREVER);
        }
    }
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(wmtx);
        if (werr.empty()) werr = std::string("ANE warmup failed: ") + e.what();
    } catch (...) {
        std::lock_guard<std::mutex> lk(wmtx);
        if (werr.empty()) werr = "ANE warmup failed with unknown exception";
    }
    warmup_err_ = std::move(werr);
}

void AneMlpEngine::start_warmup_async() {
    if (warmup_started_ || !ready_) return;
    warmup_err_.clear();
    warmup_started_ = true;
    warmup_thread_ = std::thread(&AneMlpEngine::run_warmup_4deep, this);
}

void AneMlpEngine::wait_warmup() {
    if (warmup_thread_.joinable()) {
        warmup_thread_.join();
    }
    warmup_started_ = false;
    if (!warmup_err_.empty()) {
        ready_ = false;
        std::string err = std::move(warmup_err_);
        warmup_err_.clear();
        throw std::runtime_error(err);
    }
}

id AneMlpEngine::input_texture(int slot, int sub) const {
    if (slot < 0 || slot >= MAX_SLOTS || sub < 0 || sub >= active_subs_) return nil;
    return in_io_[slot][sub].mtl_texture;
}

id AneMlpEngine::output_texture(int slot, int sub, int piece) const {
    if (slot < 0 || slot >= MAX_SLOTS || sub < 0 || sub >= active_subs_ ||
        piece < 0 || piece >= num_pieces_) return nil;
    return out_io_[slot][sub][piece].mtl_texture;
}

id AneMlpEngine::input_mtl_buffer(int slot, int sub) const {
    if (slot < 0 || slot >= MAX_SLOTS || sub < 0 || sub >= active_subs_) return nil;
    return in_io_[slot][sub].mtl_buffer;
}

id AneMlpEngine::output_mtl_buffer(int slot, int sub, int piece) const {
    if (slot < 0 || slot >= MAX_SLOTS || sub < 0 || sub >= active_subs_ ||
        piece < 0 || piece >= num_pieces_) return nil;
    return out_io_[slot][sub][piece].mtl_buffer;
}

bool AneMlpEngine::has_mtl_buffers() const {
    if (!ready_ || active_subs_ <= 0) return false;
    for (int s = 0; s < MAX_SLOTS; ++s) {
        for (int sub = 0; sub < active_subs_; ++sub) {
            if (in_io_[s][sub].mtl_buffer == nil) return false;
            for (int k = 0; k < num_pieces_; ++k) {
                if (out_io_[s][sub][k].mtl_buffer == nil) return false;
            }
        }
    }
    return true;
}

size_t AneMlpEngine::input_bytes_per_row(int slot, int sub) const {
    if (slot < 0 || slot >= MAX_SLOTS || sub < 0 || sub >= active_subs_) return 0;
    return in_io_[slot][sub].bytes_per_row;
}

size_t AneMlpEngine::output_bytes_per_row(int slot, int sub, int piece) const {
    if (slot < 0 || slot >= MAX_SLOTS || sub < 0 || sub >= active_subs_ ||
        piece < 0 || piece >= num_pieces_) return 0;
    return out_io_[slot][sub][piece].bytes_per_row;
}

size_t AneMlpEngine::input_row_stride_elems(int slot, int sub) const {
    return input_bytes_per_row(slot, sub) / sizeof(uint16_t);
}

size_t AneMlpEngine::output_row_stride_elems(int slot, int sub, int piece) const {
    return output_bytes_per_row(slot, sub, piece) / sizeof(uint16_t);
}

id AneMlpEngine::inv1_buffer(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size())) return nil;
    return layers_[layer].inv1_buf;
}

id AneMlpEngine::shared_event(int slot) const {
    if (slot < 0 || slot >= MAX_SLOTS) return nil;
    return shared_ev_[slot];
}

void AneMlpEngine::signal_event_monotonic(id shared_event, uint64_t val) noexcept {
    if (shared_event == nil || val == 0) return;
    try {
        std::lock_guard<std::mutex> lk(event_sig_mtx_);
        @try {
            id<MTLSharedEvent> sev = (id<MTLSharedEvent>)shared_event;
            if (sev.signaledValue < val) {
                sev.signaledValue = val;
            }
        } @catch (NSException*) {
        }
    } catch (...) {
    }
}

namespace {

struct AsyncWave {
    int layer = 0;
    int slot = 0;
    int sub_begin = 0;
    int n_subs = 0;
    int total_calls = 0;
    uint64_t token = 0;
    id<MTLSharedEvent> shared_event = nil;
    uint64_t signal_val = 0;
    std::atomic<int> wave_rem{0};
    std::atomic<bool> handled{false};
    std::array<std::atomic<bool>, AneMlpEngine::MAX_SUBS * AneMlpEngine::MAX_PIECES> call_left;

    AsyncWave() {
        for (auto& f : call_left) f.store(false, std::memory_order_relaxed);
    }
};

} // namespace

void AneMlpEngine::submit_wave_impl(int layer, int slot, int sub_begin, int n_subs,
                                    id shared_event, uint64_t wait_val, uint64_t signal_val) {
    if (!ready_) {
        throw std::runtime_error("AneMlpEngine::submit called when engine is not ready" +
                                 (warmup_err_.empty() ? std::string() : (": " + warmup_err_)));
    }
    if (slot < 0 || slot >= MAX_SLOTS) {
        throw std::out_of_range("AneMlpEngine::submit invalid slot: " + std::to_string(slot));
    }
    if (layer < 0 || layer >= num_layers_) {
        throw std::out_of_range("AneMlpEngine::submit invalid layer: " + std::to_string(layer));
    }
    if (sub_begin < 0 || n_subs < 0 || sub_begin + n_subs > active_subs_) {
        throw std::out_of_range("AneMlpEngine::submit invalid sub range: [" +
                                std::to_string(sub_begin) + ", " +
                                std::to_string(sub_begin + n_subs) + ") active_subs=" +
                                std::to_string(active_subs_));
    }
    if (warmup_started_) wait_warmup();

    id<MTLSharedEvent> sev = (shared_event != nil) ? (id<MTLSharedEvent>)shared_event : nil;
    const bool has_wait = (sev != nil && wait_val > 0);
    if (has_wait && event_listener_ == nil) {
        throw std::runtime_error("AneMlpEngine MTLSharedEventListener unavailable");
    }

    dispatch_group_t grp = (dispatch_group_t)grp_[slot];
    // A submit that does not wait on an event drains prior work on this slot before touching its IOSurfaces.
    // With wait_val > 0 the GPU <-> ANE event order already serializes IOSurface reuse.
    if (!has_wait) {
        if (grp != nil) {
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
        }
        std::lock_guard<std::mutex> lk(err_mtx_);
        slot_err_[slot].clear();
    }

    last_slot_ = slot;
    const int total_calls = n_subs * num_pieces_;

    // Empty wave (n_subs == 0): signal_val is still signaled, after wait_val if set, so the event sequence has no gap.
    if (total_calls <= 0) {
        if (sev != nil && signal_val > 0) {
            if (has_wait) {
                const uint64_t tok = next_pending_token_.fetch_add(1, std::memory_order_relaxed);
                auto handled = std::make_shared<std::atomic<bool>>(false);
                AneMlpEngine* self = this;
                auto abort_empty = [self, slot, grp, handled]() {
                    if (handled->exchange(true, std::memory_order_acq_rel)) return;
                    self->slot_rem_[slot].fetch_sub(1, std::memory_order_acq_rel);
                    dispatch_group_leave(grp);
                };
                {
                    std::lock_guard<std::mutex> lk(pending_mtx_);
                    pending_events_[slot].push_back(PendingEventWait{tok, sev, wait_val, signal_val, abort_empty});
                }
                slot_rem_[slot].fetch_add(1, std::memory_order_acq_rel);
                dispatch_group_enter(grp);

                auto complete_empty = [self, slot, tok, sev, signal_val, grp, handled]() {
                    if (handled->exchange(true, std::memory_order_acq_rel)) return;
                    {
                        std::lock_guard<std::mutex> lk(self->pending_mtx_);
                        auto& vec = self->pending_events_[slot];
                        vec.erase(std::remove_if(vec.begin(), vec.end(),
                                                 [tok](const PendingEventWait& p) { return p.token == tok; }),
                                  vec.end());
                    }
                    self->signal_event_monotonic(sev, signal_val);
                    self->slot_rem_[slot].fetch_sub(1, std::memory_order_acq_rel);
                    dispatch_group_leave(grp);
                };

                @try {
                    [sev notifyListener:(MTLSharedEventListener*)event_listener_
                                atValue:wait_val
                                  block:^(id<MTLSharedEvent>, uint64_t) {
                                      complete_empty();
                                  }];
                } @catch (NSException* ex) {
                    {
                        std::lock_guard<std::mutex> lk(err_mtx_);
                        if (slot_err_[slot].empty()) {
                            slot_err_[slot] = "MTLSharedEvent notifyListener exception: " + ns_ex_str(ex);
                        }
                    }
                    complete_empty();
                    throw std::runtime_error("MTLSharedEvent notifyListener failed: " + ns_ex_str(ex));
                }
            } else {
                signal_event_monotonic(sev, signal_val);
            }
        }
        return;
    }

    auto wave = std::make_shared<AsyncWave>();
    wave->layer = layer;
    wave->slot = slot;
    wave->sub_begin = sub_begin;
    wave->n_subs = n_subs;
    wave->total_calls = total_calls;
    wave->shared_event = sev;
    wave->signal_val = signal_val;
    wave->wave_rem.store(total_calls, std::memory_order_release);

    // The order matters. pending_events_ is appended first: push_back can throw and must not leave
    // unmatched dispatch_group_enter calls. Then slot_rem_ is raised and the group entered before the
    // listener is registered, so that cancel_and_drain_slots() always sees this wave.
    AneMlpEngine* self = this;
    uint64_t tok = 0;
    if (has_wait) {
        tok = next_pending_token_.fetch_add(1, std::memory_order_relaxed);
        wave->token = tok;
        auto abort_wave = [self, wave, grp]() {
            if (wave->handled.exchange(true, std::memory_order_acq_rel)) return;
            const int s = wave->slot;
            const int tot = wave->total_calls;
            self->slot_rem_[s].fetch_sub(tot, std::memory_order_acq_rel);
            for (int i = 0; i < tot; ++i) {
                dispatch_group_leave(grp);
            }
        };
        std::lock_guard<std::mutex> lk(pending_mtx_);
        pending_events_[slot].push_back(PendingEventWait{tok, sev, wait_val, signal_val, std::move(abort_wave)});
    }

    slot_rem_[slot].fetch_add(total_calls, std::memory_order_acq_rel);
    for (int i = 0; i < total_calls; ++i) {
        dispatch_group_enter(grp);
    }

    auto dispatch_wave = [self, wave, grp]() {
        const int s = wave->slot;
        const int L = wave->layer;
        const int sub0 = wave->sub_begin;
        const int ns = wave->n_subs;
        const int n_pieces = self->num_pieces_;
        const int tot = wave->total_calls;
        const int br = self->block_rows_;
        const int hw = self->hidden_width_;
        const bool c4d = self->is_conv4d_;

        // The slot was cancelled while this wave waited on the event: signal and leave without submitting.
        if (self->slot_cancelled_[s].load(std::memory_order_acquire)) {
            if (wave->shared_event != nil && wave->signal_val > 0) {
                self->signal_event_monotonic(wave->shared_event, wave->signal_val);
            }
            self->slot_rem_[s].fetch_sub(tot, std::memory_order_acq_rel);
            for (int i = 0; i < tot; ++i) {
                dispatch_group_leave(grp);
            }
            return;
        }

        const LayerData& ld = self->layers_[L];
        auto finish_call_err = [&](int idx, int sub, int k, const std::string& msg) {
            if (!wave->call_left[static_cast<size_t>(idx)].exchange(true, std::memory_order_acq_rel)) {
                {
                    std::lock_guard<std::mutex> lk(self->err_mtx_);
                    if (self->slot_err_[s].empty()) {
                        self->slot_err_[s] = "L" + std::to_string(L) + " sub" + std::to_string(sub) +
                                             " p" + std::to_string(k) + ": " + msg;
                    }
                }
                if (wave->wave_rem.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    if (wave->shared_event != nil && wave->signal_val > 0) {
                        self->signal_event_monotonic(wave->shared_event, wave->signal_val);
                    }
                }
                self->slot_rem_[s].fetch_sub(1, std::memory_order_acq_rel);
                dispatch_group_leave(grp);
            }
        };

        @autoreleasepool {
            int idx = 0;
            for (int sub = sub0; sub < sub0 + ns; ++sub) {
                for (int k = 0; k < n_pieces; ++k, ++idx) {
                    const PieceCall& pc = ld.calls[s][sub].pieces[k];
                    NSString* out_name = (NSString*)pc.out_name;
                    CVPixelBufferRef dst_pb = static_cast<CVPixelBufferRef>(self->out_io_[s][sub][k].pixel_buffer);
                    if (!pc.model || !pc.provider || !pc.options) {
                        finish_call_err(idx, sub, k, "nil model/provider/options");
                        continue;
                    }
                    const int call_idx = idx;
                    @try {
                        [(MLModel*)pc.model predictionFromFeatures:pc.provider options:pc.options
                            completionHandler:^(id<MLFeatureProvider> res, NSError* err) {
                                if (!wave->call_left[static_cast<size_t>(call_idx)].exchange(true, std::memory_order_acq_rel)) {
                                    @try {
                                        if (!res) {
                                            std::lock_guard<std::mutex> lk(self->err_mtx_);
                                            if (self->slot_err_[s].empty()) {
                                                self->slot_err_[s] = "L" + std::to_string(L) + " sub" + std::to_string(sub) +
                                                                     " p" + std::to_string(k) + ": " + ns_err_str(err, "unknown");
                                            }
                                        } else {
                                            std::string ob_err;
                                            if (!verify_or_copy_output_backing(res, out_name, dst_pb, br, hw, c4d, ob_err)) {
                                                std::lock_guard<std::mutex> lk(self->err_mtx_);
                                                if (self->slot_err_[s].empty()) {
                                                    self->slot_err_[s] = "L" + std::to_string(L) + " sub" + std::to_string(sub) +
                                                                         " p" + std::to_string(k) + ": " + ob_err;
                                                }
                                            }
                                        }
                                    } @catch (NSException* cb_ex) {
                                        std::lock_guard<std::mutex> lk(self->err_mtx_);
                                        if (self->slot_err_[s].empty()) {
                                            self->slot_err_[s] = "L" + std::to_string(L) + " sub" + std::to_string(sub) +
                                                                 " p" + std::to_string(k) + ": " + ns_ex_str(cb_ex);
                                        }
                                    } @finally {
                                        if (wave->wave_rem.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                            if (wave->shared_event != nil && wave->signal_val > 0) {
                                                self->signal_event_monotonic(wave->shared_event, wave->signal_val);
                                            }
                                        }
                                        self->slot_rem_[s].fetch_sub(1, std::memory_order_acq_rel);
                                        dispatch_group_leave(grp);
                                    }
                                }
                            }];
                    } @catch (NSException* ex) {
                        finish_call_err(call_idx, sub, k, ns_ex_str(ex));
                    }
                }
            }
        }
    };

    if (!has_wait) {
        dispatch_wave();
        return;
    }

    @try {
        [sev notifyListener:(MTLSharedEventListener*)event_listener_
                    atValue:wait_val
                      block:^(id<MTLSharedEvent>, uint64_t) {
                          if (wave->handled.exchange(true, std::memory_order_acq_rel)) return;
                          {
                              std::lock_guard<std::mutex> lk(self->pending_mtx_);
                              auto& vec = self->pending_events_[slot];
                              vec.erase(std::remove_if(vec.begin(), vec.end(),
                                                       [tok](const PendingEventWait& p) { return p.token == tok; }),
                                        vec.end());
                          }
                          dispatch_wave();
                      }];
    } @catch (NSException* ex) {
        if (!wave->handled.exchange(true, std::memory_order_acq_rel)) {
            {
                std::lock_guard<std::mutex> lk(pending_mtx_);
                auto& vec = pending_events_[slot];
                vec.erase(std::remove_if(vec.begin(), vec.end(),
                                         [tok](const PendingEventWait& p) { return p.token == tok; }),
                          vec.end());
            }
            {
                std::lock_guard<std::mutex> lk(err_mtx_);
                if (slot_err_[slot].empty()) {
                    slot_err_[slot] = "MTLSharedEvent notifyListener exception: " + ns_ex_str(ex);
                }
            }
            if (sev != nil && signal_val > 0) {
                signal_event_monotonic(sev, signal_val);
            }
            slot_rem_[slot].fetch_sub(total_calls, std::memory_order_acq_rel);
            for (int i = 0; i < total_calls; ++i) {
                dispatch_group_leave(grp);
            }
        }
        throw std::runtime_error("MTLSharedEvent notifyListener failed: " + ns_ex_str(ex));
    }
}

void AneMlpEngine::submit_slot(int layer, int slot, int n_subs) {
    submit_wave_impl(layer, slot, 0, n_subs, nil, 0, 0);
}

void AneMlpEngine::submit_slot_async_event(int layer, int slot, int n_subs,
                                           id shared_event, uint64_t wait_val, uint64_t signal_val) {
    submit_wave_impl(layer, slot, 0, n_subs, shared_event, wait_val, signal_val);
}

bool AneMlpEngine::is_slot_done(int slot) const {
    if (slot < 0 || slot >= MAX_SLOTS) return true;
    return slot_rem_[slot].load(std::memory_order_acquire) == 0;
}

bool AneMlpEngine::has_slot_error(int slot) const {
    if (slot < 0 || slot >= MAX_SLOTS) return false;
    std::lock_guard<std::mutex> lk(err_mtx_);
    return !slot_err_[slot].empty();
}

std::string AneMlpEngine::take_slot_error(int slot) {
    if (slot < 0 || slot >= MAX_SLOTS) return {};
    std::lock_guard<std::mutex> lk(err_mtx_);
    std::string err = std::move(slot_err_[slot]);
    slot_err_[slot].clear();
    return err;
}

void AneMlpEngine::wait_slot(int slot) {
    if (slot < 0 || slot >= MAX_SLOTS) {
        throw std::out_of_range("AneMlpEngine::wait_slot invalid slot: " + std::to_string(slot));
    }
    if (grp_[slot] != nil) {
        dispatch_group_wait((dispatch_group_t)grp_[slot], DISPATCH_TIME_FOREVER);
    }
    std::string err;
    {
        std::lock_guard<std::mutex> lk(err_mtx_);
        if (!slot_err_[slot].empty()) {
            err = std::move(slot_err_[slot]);
            slot_err_[slot].clear();
        }
    }
    if (!err.empty()) {
        throw std::runtime_error("ANE MLP prediction failed: " + err);
    }
}

void AneMlpEngine::cancel_and_drain_slots() noexcept {
    if (warmup_thread_.joinable() && warmup_thread_.get_id() != std::this_thread::get_id()) {
        try {
            warmup_thread_.join();
        } catch (...) {
        }
    }
    warmup_started_ = false;
    // A failed warmup leaves the engine not ready.
    if (!warmup_err_.empty()) {
        ready_ = false;
    }

    // Step 1: mark every slot cancelled and abort the waves that still wait on a listener (each abort
    // claims wave->handled and leaves grp_[s]). The shared events are not signaled yet: that would release
    // GPU command buffers that read or overwrite the IOSurfaces while submitted CoreML calls still run.
    std::vector<std::pair<id, uint64_t>> to_signal_after_drain;
    for (int s = 0; s < MAX_SLOTS; ++s) {
        slot_cancelled_[s].store(true, std::memory_order_release);
        std::vector<PendingEventWait> pending;
        try {
            std::lock_guard<std::mutex> lk(pending_mtx_);
            pending.swap(pending_events_[s]);
        } catch (...) {
        }
        for (const auto& p : pending) {
            if (p.abort_pending) {
                try { p.abort_pending(); } catch (...) {}
            }
            if (p.shared_event != nil) {
                const uint64_t target_val = std::max(p.wait_val, p.signal_val);
                try { to_signal_after_drain.emplace_back(p.shared_event, target_val); } catch (...) {}
            }
        }
    }

    // Step 2: wait for the calls already submitted, until no IOSurface is in use.
    for (int s = 0; s < MAX_SLOTS; ++s) {
        if (grp_[s] != nil) {
            dispatch_group_wait((dispatch_group_t)grp_[s], DISPATCH_TIME_FOREVER);
        }
        try {
            std::lock_guard<std::mutex> lk(pending_mtx_);
            pending_events_[s].clear();
        } catch (...) {
        }
        try {
            std::lock_guard<std::mutex> lk(err_mtx_);
            slot_err_[s].clear();
        } catch (...) {
        }
        slot_rem_[s].store(0, std::memory_order_release);
        slot_cancelled_[s].store(false, std::memory_order_release);
    }

    // Step 3: all ANE work has finished and no IOSurface is in use. Advance the pending shared events
    // so that GPU command buffers waiting on them are released.
    for (const auto& ev : to_signal_after_drain) {
        signal_event_monotonic(ev.first, ev.second);
    }
}

void AneMlpEngine::drain_all_slots() noexcept {
    cancel_and_drain_slots();
}

void AneMlpEngine::submit(int layer, int slot, int n_subs) {
    submit_slot(layer, slot, n_subs);
}

void AneMlpEngine::wait() {
    wait_slot(last_slot_);
}

} // namespace mi
