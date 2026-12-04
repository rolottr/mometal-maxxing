// Qwen4 input projections on the Neural Engine. See qwen4_ane.hpp.
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include "qwen4_ane.hpp"

#include "ane_builder.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace q4m {

namespace {

constexpr OSType kPlaneFormat = 0x4C303068;   // 'L00h': one FP16 component

std::string ns_err(NSError* e) { return e ? std::string([[e localizedDescription] UTF8String]) : std::string("unknown error"); }

// Rows per dispatch, from the input declaration "tensor<fp16, [1, K, 1, S]> x" of model.mil.
int pack_rows(const std::string& mlc) {
    std::ifstream f(mlc + "/model.mil");
    std::string head(4096, '\0');
    f.read(head.data(), static_cast<std::streamsize>(head.size()));
    head.resize(static_cast<size_t>(f.gcount()));
    const size_t fm = head.find("func main<");
    const size_t tp = fm == std::string::npos ? fm : head.find("tensor<fp16, [", fm);
    if (tp == std::string::npos) return 0;
    int dims[4] = {0, 0, 0, 0};
    if (std::sscanf(head.c_str() + tp, "tensor<fp16, [%d, %d, %d, %d]>", &dims[0], &dims[1], &dims[2], &dims[3]) != 4) return 0;
    return dims[3];
}

}  // namespace

struct AneProj::Impl {
    struct Plane {
        CVPixelBufferRef pb = nullptr;
        MLMultiArray* ma = nil;
        id<MTLBuffer> buf = nil;
        size_t bpr = 0;
    };
    struct Call {
        id<MLFeatureProvider> prov = nil;
        MLPredictionOptions* opts = nil;
    };
    struct Pack {
        MLModel* model = nil;
        int out_plane = 0;
        Call calls[kSlots][8];
    };
    id<MTLDevice> dev = nil;
    std::vector<Plane> planes;   // [plane][slot][sub]
    std::vector<Pack> packs;     // [layer]
    int n_subs = 2;
    id<MTLSharedEvent> gpu_ev[kSlots] = {nil, nil}, ane_ev[kSlots] = {nil, nil};
    MTLSharedEventListener* listener = nil;
    dispatch_queue_t queue = nil;
    std::mutex err_mtx;
    std::string err;
    std::atomic<int> in_flight{0};

    Plane& plane(int p, int slot, int sub) { return planes[(size_t(p) * kSlots + size_t(slot)) * size_t(n_subs) + size_t(sub)]; }
    void fail(const std::string& e) {
        std::lock_guard<std::mutex> lk(err_mtx);
        if (err.empty()) err = e;
    }
    static void raise(id<MTLSharedEvent> ev, uint64_t v) {
        if (ev.signaledValue < v) ev.signaledValue = v;
    }
    // The planes' IOSurface references: each CVPixelBufferCreate holds one (released here), each no-copy MTLBuffer one
    // more (released by its deallocator). Also runs when the AneProj constructor throws.
    ~Impl() {
        for (auto& P : planes) {
            P.ma = nil;
            P.buf = nil;
            if (P.pb) CVPixelBufferRelease(P.pb);
            P.pb = nullptr;
        }
    }
};

AneProj::AneProj(id<MTLDevice> dev, const std::string& dir, const std::string& fmt, const std::vector<bool>& is_attn,
                 const uint32_t channels[PLANES], int max_chunk)
    : impl_(std::make_unique<Impl>()) {
    const auto t0 = std::chrono::steady_clock::now();
    Impl& I = *impl_;
    I.dev = dev;
    const int n_layers = static_cast<int>(is_attn.size());
    // Every bundle must match the integrity sum written when it was built: a damaged model.mil can crash CoreML's loader.
    for (int L = 0; L < n_layers; ++L) {
        std::string why;
        if (!mi::ane_linear_bundle_check(dir + "/L" + std::to_string(L) + "_in_" + fmt + ".mlmodelc", &why)) throw std::runtime_error(why);
    }
    rows_ = pack_rows(dir + "/L0_in_" + fmt + ".mlmodelc");
    if (rows_ < 16 || rows_ > 1024) throw std::runtime_error("ANE pack " + dir + "/L0_in_" + fmt + ".mlmodelc: cannot read its rows");
    subs_ = std::max(1, (max_chunk + rows_ - 1) / rows_);
    if (subs_ > 8) throw std::runtime_error("ANE packs: too many sub-blocks per chunk");
    I.n_subs = subs_;

    // IO planes: an IOSurface-backed CVPixelBuffer (width = tokens, height = channels), the MLMultiArray CoreML reads or
    // writes, and a no-copy MTLBuffer over the same pages for the GPU.
    I.planes.resize(size_t(PLANES) * kSlots * size_t(subs_));
    const size_t page = static_cast<size_t>(getpagesize());
    for (int p = 0; p < PLANES; ++p) {
        for (int s = 0; s < kSlots; ++s) {
            for (int b = 0; b < subs_; ++b) {
                Impl::Plane& P = I.plane(p, s, b);
                NSDictionary* attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}, (id)kCVPixelBufferMetalCompatibilityKey : @YES};
                if (CVPixelBufferCreate(kCFAllocatorDefault, size_t(rows_), channels[p], kPlaneFormat, (__bridge CFDictionaryRef)attrs,
                                        &P.pb) != kCVReturnSuccess || P.pb == nullptr)
                    throw std::runtime_error("ANE packs: CVPixelBufferCreate failed");
                IOSurfaceRef surf = CVPixelBufferGetIOSurface(P.pb);
                IOSurfaceLock(surf, 0, nullptr);
                void* base = IOSurfaceGetBaseAddress(surf);
                P.bpr = IOSurfaceGetBytesPerRow(surf);
                const size_t alloc = IOSurfaceGetAllocSize(surf);
                std::memset(base, 0, P.bpr * channels[p]);
                IOSurfaceUnlock(surf, 0, nullptr);
                if (base == nullptr || (reinterpret_cast<uintptr_t>(base) % page) != 0 || P.bpr % 2 != 0 || IOSurfaceGetPlaneCount(surf) > 1)
                    throw std::runtime_error("ANE packs: IOSurface is not page-aligned single-plane memory");
                if (b == 0 && s == 0) stride_[p] = static_cast<uint32_t>(P.bpr / 2);
                else if (stride_[p] != P.bpr / 2) throw std::runtime_error("ANE packs: IOSurface row strides differ");
                CVPixelBufferRetain(P.pb);
                CVPixelBufferRef keep = P.pb;
                P.buf = [dev newBufferWithBytesNoCopy:base length:(alloc + page - 1) / page * page options:MTLResourceStorageModeShared
                                          deallocator:^(void*, NSUInteger) { CVPixelBufferRelease(keep); }];
                if (P.buf == nil) {
                    CVPixelBufferRelease(keep);
                    throw std::runtime_error("ANE packs: no-copy MTLBuffer over the IOSurface failed");
                }
                P.ma = [[MLMultiArray alloc] initWithPixelBuffer:P.pb shape:@[@1, @(channels[p]), @1, @(rows_)]];
                if (P.ma == nil) throw std::runtime_error("ANE packs: MLMultiArray over the IOSurface failed");
            }
        }
    }

    // Load the packs on up to 8 threads; each gets a provider and output backing per (slot, sub).
    I.packs.resize(size_t(n_layers));
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < std::min(8, n_layers); ++t) {
        th.emplace_back([&, this]() {
            @autoreleasepool {
                MLModelConfiguration* cfg = [MLModelConfiguration new];
                cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                for (int L; (L = next.fetch_add(1)) < n_layers;) {
                    const std::string path = dir + "/L" + std::to_string(L) + "_in_" + fmt + ".mlmodelc";
                    NSError* e = nil;
                    MLModel* m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]]
                                                   configuration:cfg error:&e];
                    if (m == nil) {
                        I.fail("cannot load " + path + ": " + ns_err(e));
                        return;
                    }
                    Impl::Pack& pk = I.packs[size_t(L)];
                    pk.model = m;
                    pk.out_plane = is_attn[size_t(L)] ? OUT_ATTN : OUT_GDN;
                    for (int s = 0; s < kSlots; ++s) {
                        for (int b = 0; b < subs_; ++b) {
                            MLFeatureValue* fv = [MLFeatureValue featureValueWithMultiArray:I.plane(IN_X, s, b).ma];
                            pk.calls[s][b].prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : fv} error:&e];
                            if (pk.calls[s][b].prov == nil) {
                                I.fail("feature provider for " + path + ": " + ns_err(e));
                                return;
                            }
                            MLPredictionOptions* o = [MLPredictionOptions new];
                            o.outputBackings = @{@"y" : I.plane(pk.out_plane, s, b).ma};
                            pk.calls[s][b].opts = o;
                        }
                    }
                }
            }
        });
    }
    for (auto& t : th) t.join();
    if (!I.err.empty()) throw std::runtime_error("ANE packs: " + I.err);

    for (int s = 0; s < kSlots; ++s) {
        I.gpu_ev[s] = [dev newSharedEvent];
        I.ane_ev[s] = [dev newSharedEvent];
    }
    I.queue = dispatch_queue_create("mometal.qwen4.ane", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT,
                                                                                                    QOS_CLASS_USER_INTERACTIVE, 0));
    I.listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:I.queue];

    // Run every pack once (the first prediction finishes the ANE compile and makes the program resident), and check that
    // CoreML wrote into the output backing.
    @autoreleasepool {
        for (size_t i = 0; i < I.packs.size(); ++i) {
            Impl::Pack& pk = I.packs[i];
            NSError* e = nil;
            id<MLFeatureProvider> r = [pk.model predictionFromFeatures:pk.calls[0][0].prov options:pk.calls[0][0].opts error:&e];
            if (r == nil) throw std::runtime_error("ANE packs: warm-up of pack L" + std::to_string(i) + " failed: " + ns_err(e));
            MLMultiArray* got = [r featureValueForName:@"y"].multiArrayValue;
            if (got.pixelBuffer != I.plane(pk.out_plane, 0, 0).pb)
                throw std::runtime_error("ANE packs: CoreML did not write into the IOSurface output backing");
        }
    }
    load_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

AneProj::~AneProj() {
    Impl& I = *impl_;
    // Wait for queued and running predictions (they touch the planes and events); Impl's destructor releases the planes.
    for (int i = 0; i < 10000 && I.in_flight.load() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

id AneProj::buffer(Plane p, int slot, int sub) const { return impl_->plane(p, slot, sub).buf; }
id AneProj::gpu_event(int slot) const { return impl_->gpu_ev[slot]; }
id AneProj::ane_event(int slot) const { return impl_->ane_ev[slot]; }

std::string AneProj::take_error() {
    std::lock_guard<std::mutex> lk(impl_->err_mtx);
    std::string e;
    e.swap(impl_->err);
    return e;
}

void AneProj::release_waits() {
    for (int s = 0; s < kSlots; ++s) Impl::raise(impl_->ane_ev[s], ane_val_[s]);
}

void AneProj::abandon() {
    Impl& I = *impl_;
    for (int s = 0; s < kSlots; ++s) Impl::raise(I.gpu_ev[s], gpu_val_[s]);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (I.in_flight.load() > 0 && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (I.in_flight.load() > 0) std::fprintf(stderr, "[qwen4] ANE: %d pack runs still in flight after a failed prefill\n", I.in_flight.load());
    release_waits();
    take_error();
}

void AneProj::submit(int layer, int slot, int n_subs, uint64_t wait, uint64_t signal) {
    Impl* I = impl_.get();
    if (layer < 0 || size_t(layer) >= I->packs.size() || slot < 0 || slot >= kSlots || n_subs < 1 || n_subs > subs_)
        throw std::out_of_range("AneProj::submit: bad layer, slot or sub-block count");
    Impl::Pack* pk = &I->packs[size_t(layer)];
    id<MTLSharedEvent> done_ev = I->ane_ev[slot];
    I->in_flight.fetch_add(1);
    [I->gpu_ev[slot] notifyListener:I->listener atValue:wait block:^(id<MTLSharedEvent>, uint64_t) {
        auto left = std::make_shared<std::atomic<int>>(n_subs);
        for (int b = 0; b < n_subs; ++b) {
            const Impl::Call& c = pk->calls[slot][b];
            CVPixelBufferRef want = I->plane(pk->out_plane, slot, b).pb;
            [pk->model predictionFromFeatures:c.prov options:c.opts completionHandler:^(id<MLFeatureProvider> r, NSError* e) {
                if (r == nil) I->fail("L" + std::to_string(layer) + " pack: " + ns_err(e));
                else if ([r featureValueForName:@"y"].multiArrayValue.pixelBuffer != want)
                    I->fail("L" + std::to_string(layer) + " pack: CoreML did not write into the output backing");
                if (left->fetch_sub(1) == 1) {
                    Impl::raise(done_ev, signal);
                    I->in_flight.fetch_sub(1);
                }
            }];
        }
    }];
}

}  // namespace q4m
