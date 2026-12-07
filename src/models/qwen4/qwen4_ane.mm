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
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace q4m {

namespace {

constexpr OSType kPlaneFormat = 0x4C303068;   // 'L00h': one FP16 component

std::string ns_err(NSError* e) { return e ? std::string([[e localizedDescription] UTF8String]) : std::string("unknown error"); }

std::string read_mil_head(const std::string& mlc) {
    std::ifstream f(mlc + "/model.mil");
    std::string head(8192, '\0');
    f.read(head.data(), static_cast<std::streamsize>(head.size()));
    head.resize(static_cast<size_t>(f.gcount()));
    return head;
}

// Rows per dispatch, from the input declaration "tensor<fp16, [1, K, 1, S]> x" of model.mil.
int pack_rows(const std::string& mlc) {
    const std::string head = read_mil_head(mlc);
    const size_t fm = head.find("func main<");
    const size_t tp = fm == std::string::npos ? fm : head.find("tensor<fp16, [", fm);
    if (tp == std::string::npos) return 0;
    int dims[4] = {0, 0, 0, 0};
    if (std::sscanf(head.c_str() + tp, "tensor<fp16, [%d, %d, %d, %d]>", &dims[0], &dims[1], &dims[2], &dims[3]) != 4) return 0;
    return dims[3];
}

// Output channels O from "tensor<fp16, [1, O, 1, S]> y = ..." in model.mil
// (handles both single `conv(` and split K==4096 `add(x = y0, y = y1)` outputs).
uint32_t pack_out_channels(const std::string& mlc) {
    const std::string head = read_mil_head(mlc);
    size_t yp = head.find("> y = conv(");
    if (yp == std::string::npos) yp = head.find("> y = add(");
    if (yp == std::string::npos) yp = head.find("> y = ");
    if (yp == std::string::npos) return 0;
    const size_t tp = head.rfind("tensor<fp16, [", yp);
    if (tp == std::string::npos) return 0;
    int dims[4] = {0, 0, 0, 0};
    if (std::sscanf(head.c_str() + tp, "tensor<fp16, [%d, %d, %d, %d]>", &dims[0], &dims[1], &dims[2], &dims[3]) != 4 || dims[1] <= 0)
        return 0;
    return static_cast<uint32_t>(dims[1]);
}

bool same_backing_iosurface(CVPixelBufferRef got_pb, CVPixelBufferRef want_pb) {
    if (got_pb == want_pb) return true;
    if (!got_pb || !want_pb) return false;
    IOSurfaceRef gs = CVPixelBufferGetIOSurface(got_pb);
    IOSurfaceRef ws = CVPixelBufferGetIOSurface(want_pb);
    return gs != nullptr && ws != nullptr && IOSurfaceGetID(gs) == IOSurfaceGetID(ws);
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
        int in_plane = 0;
        int out_plane = 0;
        std::string label;
        Call calls[kSlots][8];
    };
    id<MTLDevice> dev = nil;
    std::vector<Plane> planes;   // [plane][slot][sub]
    std::vector<Pack> packs_in;  // [layer]
    std::vector<Pack> packs_sh;  // [layer] (empty if !has_sh_)
    std::vector<Pack> packs_out; // [layer] (empty if !has_out_)
    int n_subs = 2;
    id<MTLSharedEvent> gpu_ev[kSlots] = {}, ane_ev[kSlots] = {};
    MTLSharedEventListener* listener = nil;
    dispatch_queue_t queue = nil;
    std::mutex err_mtx;
    std::mutex ev_mtx;
    std::string err;
    std::atomic<int> in_flight{0};
    std::atomic<bool> cancelled{false};

    Plane& plane(int p, int slot, int sub) { return planes[(size_t(p) * kSlots + size_t(slot)) * size_t(n_subs) + size_t(sub)]; }
    void fail(const std::string& e) {
        std::lock_guard<std::mutex> lk(err_mtx);
        if (err.empty()) err = e;
    }
    void raise(id<MTLSharedEvent> ev, uint64_t v) {
        std::lock_guard<std::mutex> lk(ev_mtx);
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
                 const uint32_t channels[PLANES], int max_chunk, bool skip_bundle_check)
    : impl_(std::make_shared<Impl>()) {
    const auto t0 = std::chrono::steady_clock::now();
    Impl& I = *impl_;
    I.dev = dev;
    const int n_layers = static_cast<int>(is_attn.size());
    for (int p = 0; p < PLANES; ++p) channels_[p] = channels[p];

    // Inspect optional pack family (L<i>_sh) and detect actual OUT_ATTN channel count (with/without index_qk_proj).
    auto all_exist = [&](const char* suffix) {
        for (int L = 0; L < n_layers; ++L) {
            std::error_code fec;
            if (!std::filesystem::is_regular_file(dir + "/L" + std::to_string(L) + suffix + fmt + ".mlmodelc/model.mil", fec) || fec)
                return false;
        }
        return n_layers > 0;
    };
    has_sh_ = channels_[OUT_D] > 0 && all_exist("_sh_");
    has_out_ = channels_[OUT_D] > 0 && channels_[IN_OUT] > 0 && all_exist("_out_");
    if (!has_sh_ && !has_out_) channels_[OUT_D] = 0;
    if (!has_out_) channels_[IN_OUT] = 0;

    for (int L = 0; L < n_layers; ++L) {
        if (is_attn[size_t(L)]) {
            const uint32_t oc = pack_out_channels(dir + "/L" + std::to_string(L) + "_in_" + fmt + ".mlmodelc");
            if (oc > 0) channels_[OUT_ATTN] = oc;
            break;
        }
    }

    struct PackJob {
        std::string path;
        std::string label;
        Impl::Pack* dst = nullptr;
        int in_plane = 0;
        int out_plane = 0;
    };
    I.packs_in.resize(size_t(n_layers));
    if (has_sh_) I.packs_sh.resize(size_t(n_layers));
    if (has_out_) I.packs_out.resize(size_t(n_layers));
    std::vector<PackJob> jobs;
    jobs.reserve(size_t(n_layers) * (1u + (has_sh_ ? 1u : 0u) + (has_out_ ? 1u : 0u)));
    for (int L = 0; L < n_layers; ++L) {
        jobs.push_back({dir + "/L" + std::to_string(L) + "_in_" + fmt + ".mlmodelc", "L" + std::to_string(L) + "_in",
                        &I.packs_in[size_t(L)], IN_X, is_attn[size_t(L)] ? OUT_ATTN : OUT_GDN});
        if (has_sh_)
            jobs.push_back({dir + "/L" + std::to_string(L) + "_sh_" + fmt + ".mlmodelc", "L" + std::to_string(L) + "_sh",
                            &I.packs_sh[size_t(L)], IN_X, OUT_D});
        if (has_out_)
            jobs.push_back({dir + "/L" + std::to_string(L) + "_out_" + fmt + ".mlmodelc", "L" + std::to_string(L) + "_out",
                            &I.packs_out[size_t(L)], IN_OUT, OUT_D});
    }

    // Every bundle must match the integrity sum written when it was built unless already verified by verify_ane_linear_packs.
    if (!skip_bundle_check) {
        std::atomic<size_t> next_chk{0};
        const size_t nw = std::max<size_t>(1, std::min<size_t>(8, jobs.size()));
        std::vector<std::thread> th;
        th.reserve(nw);
        for (size_t w = 0; w < nw; ++w) {
            th.emplace_back([&]() {
                for (size_t j; (j = next_chk.fetch_add(1)) < jobs.size();) {
                    std::string why;
                    if (!mi::ane_linear_bundle_check(jobs[j].path, &why)) {
                        I.fail(why);
                        return;
                    }
                }
            });
        }
        for (auto& t : th) t.join();
        if (!I.err.empty()) throw std::runtime_error(I.err);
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
        if (channels_[p] == 0) continue;
        for (int s = 0; s < kSlots; ++s) {
            for (int b = 0; b < subs_; ++b) {
                Impl::Plane& P = I.plane(p, s, b);
                NSDictionary* attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}, (id)kCVPixelBufferMetalCompatibilityKey : @YES};
                if (CVPixelBufferCreate(kCFAllocatorDefault, size_t(rows_), channels_[p], kPlaneFormat, (__bridge CFDictionaryRef)attrs,
                                        &P.pb) != kCVReturnSuccess || P.pb == nullptr)
                    throw std::runtime_error("ANE packs: CVPixelBufferCreate failed");
                IOSurfaceRef surf = CVPixelBufferGetIOSurface(P.pb);
                if (surf == nullptr)
                    throw std::runtime_error("ANE packs: CVPixelBuffer has no backing IOSurface");
                IOSurfaceLock(surf, 0, nullptr);
                void* base = IOSurfaceGetBaseAddress(surf);
                P.bpr = IOSurfaceGetBytesPerRow(surf);
                const size_t alloc = IOSurfaceGetAllocSize(surf);
                const size_t need_bytes = P.bpr * size_t(channels_[p]);
                const bool ok_surf = (base != nullptr && alloc >= need_bytes && (reinterpret_cast<uintptr_t>(base) % page) == 0 &&
                                      (P.bpr % 2) == 0 && IOSurfaceGetPlaneCount(surf) <= 1);
                if (ok_surf) std::memset(base, 0, need_bytes);
                IOSurfaceUnlock(surf, 0, nullptr);
                if (!ok_surf)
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
                P.ma = [[MLMultiArray alloc] initWithPixelBuffer:P.pb shape:@[@1, @(channels_[p]), @1, @(rows_)]];
                if (P.ma == nil) throw std::runtime_error("ANE packs: MLMultiArray over the IOSurface failed");
            }
        }
    }

    // Load all packs on up to 8 threads; each gets a provider and output backing per (slot, sub).
    {
        std::atomic<size_t> next{0};
        const size_t nw = std::max<size_t>(1, std::min<size_t>(8, jobs.size()));
        std::vector<std::thread> th;
        th.reserve(nw);
        for (size_t t = 0; t < nw; ++t) {
            th.emplace_back([&, this]() {
                @autoreleasepool {
                    MLModelConfiguration* cfg = [MLModelConfiguration new];
                    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                    for (size_t j; (j = next.fetch_add(1)) < jobs.size();) {
                        const PackJob& jb = jobs[j];
                        NSError* e = nil;
                        MLModel* m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:jb.path.c_str()]]
                                                       configuration:cfg error:&e];
                        if (m == nil) {
                            I.fail("cannot load " + jb.path + ": " + ns_err(e));
                            return;
                        }
                        Impl::Pack& pk = *jb.dst;
                        pk.model = m;
                        pk.in_plane = jb.in_plane;
                        pk.out_plane = jb.out_plane;
                        pk.label = jb.label;
                        for (int s = 0; s < kSlots; ++s) {
                            for (int b = 0; b < subs_; ++b) {
                                MLFeatureValue* fv = [MLFeatureValue featureValueWithMultiArray:I.plane(pk.in_plane, s, b).ma];
                                pk.calls[s][b].prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : fv} error:&e];
                                if (pk.calls[s][b].prov == nil) {
                                    I.fail("feature provider for " + jb.path + ": " + ns_err(e));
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
    }
    if (!I.err.empty()) throw std::runtime_error("ANE packs: " + I.err);

    for (int s = 0; s < kSlots; ++s) {
        I.gpu_ev[s] = [dev newSharedEvent];
        I.ane_ev[s] = [dev newSharedEvent];
    }
    I.queue = dispatch_queue_create("mometal.qwen4.ane", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT,
                                                                                                    QOS_CLASS_USER_INTERACTIVE, 0));
    I.listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:I.queue];

    // Warm up every pack once in parallel across distinct (slot, sub) IOSurfaces so the ANE compiles and caches every
    // program and we verify CoreML writes directly into each IOSurface output backing.
    {
        const size_t max_w = static_cast<size_t>(kSlots * subs_);
        const size_t nw = std::max<size_t>(1, std::min({size_t(8), max_w, jobs.size()}));
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        th.reserve(nw);
        for (size_t w = 0; w < nw; ++w) {
            const int ws = static_cast<int>(w / size_t(subs_));
            const int wb = static_cast<int>(w % size_t(subs_));
            th.emplace_back([&, ws, wb]() {
                @autoreleasepool {
                    for (size_t j; (j = next.fetch_add(1)) < jobs.size();) {
                        Impl::Pack& pk = *jobs[j].dst;
                        NSError* e = nil;
                        id<MLFeatureProvider> r = [pk.model predictionFromFeatures:pk.calls[ws][wb].prov options:pk.calls[ws][wb].opts error:&e];
                        if (r == nil) {
                            I.fail("warm-up of pack " + pk.label + " failed: " + ns_err(e));
                            return;
                        }
                        MLMultiArray* got = [r featureValueForName:@"y"].multiArrayValue;
                        if (!same_backing_iosurface(got.pixelBuffer, I.plane(pk.out_plane, ws, wb).pb)) {
                            I.fail("CoreML did not write into the IOSurface output backing for " + pk.label);
                            return;
                        }
                    }
                }
            });
        }
        for (auto& t : th) t.join();
    }
    if (!I.err.empty()) throw std::runtime_error("ANE packs: " + I.err);
    load_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

AneProj::~AneProj() {
    if (impl_ && impl_->in_flight.load() > 0) abandon();
}

id AneProj::buffer(Plane p, int slot, int sub) const { return impl_->plane(p, slot, sub).buf; }
std::vector<id> AneProj::all_buffers() const {
    std::vector<id> out;
    for (const auto& P : impl_->planes)
        if (P.buf != nil) out.push_back(P.buf);
    return out;
}
id AneProj::gpu_event(int slot) const { return impl_->gpu_ev[slot]; }
id AneProj::ane_event(int slot) const { return impl_->ane_ev[slot]; }

std::string AneProj::take_error() {
    std::lock_guard<std::mutex> lk(impl_->err_mtx);
    std::string e;
    e.swap(impl_->err);
    return e;
}

void AneProj::release_waits() {
    for (int s = 0; s < kSlots; ++s) impl_->raise(impl_->ane_ev[s], ane_val_[s]);
}

void AneProj::abandon() {
    Impl& I = *impl_;
    // Set cancelled BEFORE raising gpu_ev so queued listeners short-circuit instead of firing
    // concurrent CoreML predictions against the same per-slot IOSurfaces.
    I.cancelled.store(true, std::memory_order_release);
    for (int s = 0; s < kSlots; ++s) I.raise(I.gpu_ev[s], gpu_val_[s]);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (I.in_flight.load(std::memory_order_acquire) > 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (I.in_flight.load(std::memory_order_acquire) > 0)
        std::fprintf(stderr, "[qwen4] ANE: %d pack runs still in flight after a failed prefill\n",
                     I.in_flight.load(std::memory_order_acquire));
    release_waits();
    take_error();
    if (I.in_flight.load(std::memory_order_acquire) == 0) {
        I.cancelled.store(false, std::memory_order_release);
    }
}

void AneProj::ping() {
    Impl& I = *impl_;
    if (I.packs_in.empty() || I.in_flight.load(std::memory_order_acquire) > 0) return;
    @autoreleasepool {
        Impl::Pack& pk = I.packs_in[0];
        NSError* e = nil;
        (void)[pk.model predictionFromFeatures:pk.calls[0][0].prov options:pk.calls[0][0].opts error:&e];
    }
}

void AneProj::submit(int layer, int slot, int n_subs, uint64_t wait, uint64_t signal, PackKind kind) {
    std::shared_ptr<Impl> I = impl_;
    auto& vec = (kind == PACK_IN) ? I->packs_in : ((kind == PACK_SH) ? I->packs_sh : I->packs_out);
    if (layer < 0 || size_t(layer) >= vec.size() || slot < 0 || slot >= kSlots || n_subs < 1 || n_subs > subs_)
        throw std::out_of_range("AneProj::submit: bad layer, kind, slot or sub-block count");
    Impl::Pack* pk = &vec[size_t(layer)];
    id<MTLSharedEvent> done_ev = I->ane_ev[slot];
    I->in_flight.fetch_add(1, std::memory_order_acq_rel);
    @try {
        [I->gpu_ev[slot] notifyListener:I->listener atValue:wait block:^(id<MTLSharedEvent>, uint64_t) {
            if (I->cancelled.load(std::memory_order_acquire)) {
                I->raise(done_ev, signal);
                I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
                return;
            }
            auto left = std::make_shared<std::atomic<int>>(n_subs);
            auto finish_one = [I, left, done_ev, signal]() {
                if (left->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    I->raise(done_ev, signal);
                    I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
                }
            };
            for (int b = 0; b < n_subs; ++b) {
                if (I->cancelled.load(std::memory_order_acquire)) {
                    finish_one();
                    continue;
                }
                const Impl::Call& c = pk->calls[slot][b];
                CVPixelBufferRef want = I->plane(pk->out_plane, slot, b).pb;
                @try {
                    [pk->model predictionFromFeatures:c.prov options:c.opts completionHandler:^(id<MLFeatureProvider> r, NSError* e) {
                        @try {
                            if (r == nil) I->fail(pk->label + " pack: " + ns_err(e));
                            else if (!same_backing_iosurface([r featureValueForName:@"y"].multiArrayValue.pixelBuffer, want))
                                I->fail(pk->label + " pack: CoreML did not write into the output backing");
                        } @catch (NSException* ex) {
                            I->fail(pk->label + " pack exception: " + (ex.reason ? std::string([ex.reason UTF8String]) : "NSException"));
                        }
                        finish_one();
                    }];
                } @catch (NSException* ex) {
                    I->fail(pk->label + " pack submit exception: " + (ex.reason ? std::string([ex.reason UTF8String]) : "NSException"));
                    finish_one();
                }
            }
        }];
    } @catch (NSException* ex) {
        I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
        throw std::runtime_error("AneProj::submit notifyListener exception: " +
                                 (ex.reason ? std::string([ex.reason UTF8String]) : std::string("NSException")));
    }
}

}  // namespace q4m
