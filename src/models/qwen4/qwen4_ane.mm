// Qwen4 input projections on the Neural Engine. See qwen4_ane.hpp.
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include "qwen4_ane.hpp"

#include "ane_builder.hpp"
#include "ane_runtime.hpp"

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

struct AneProj::Impl {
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
    std::vector<mi::AneIoPlane> planes; // [plane][slot][sub]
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
    // Bumped by abandon(): a listener of an older epoch skips its pack (raising its event only).
    std::atomic<uint64_t> epoch{0};
    std::atomic<bool> poisoned{false};
    // Last values handed out per slot (only the encoding thread raises them; error paths read them from any thread).
    std::atomic<uint64_t> gpu_val[kSlots] = {}, ane_val[kSlots] = {};
    // Last values submitted per slot, enforcing strict monotonicity across submit() calls.
    std::atomic<uint64_t> last_sub_wait[kSlots] = {}, last_sub_sig[kSlots] = {};

    mi::AneIoPlane& plane(int p, int slot, int sub) {
        return planes[(size_t(p) * kSlots + size_t(slot)) * size_t(n_subs) + size_t(sub)];
    }
    void fail(const std::string& e) {
        std::lock_guard<std::mutex> lk(err_mtx);
        if (err.empty()) err = e;
    }
    void raise(id<MTLSharedEvent> ev, uint64_t v) {
        mi::monotonic_signal_shared_event(ev, v, ev_mtx);
    }
    void release_waits() {
        epoch.fetch_add(1, std::memory_order_acq_rel);
        for (int s = 0; s < kSlots; ++s) raise(ane_ev[s], ane_val[s].load(std::memory_order_acquire));
    }
    ~Impl() {
        for (auto& P : planes) mi::destroy_ane_io_plane(P);
    }
};

AneProj::AneProj(id<MTLDevice> dev, const std::string& dir, const std::string& fmt, const std::vector<bool>& is_attn,
                 const uint32_t channels[PLANES], int max_chunk, bool skip_bundle_check, bool want_sh, bool want_out)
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
    has_sh_ = want_sh && channels_[OUT_D] > 0 && all_exist("_sh_");
    has_out_ = want_out && channels_[OUT_D] > 0 && channels_[IN_OUT] > 0 && all_exist("_out_");
    if (!has_sh_ && !has_out_) channels_[OUT_D] = 0;
    if (!has_out_) channels_[IN_OUT] = 0;

    for (int L = 0; L < n_layers; ++L) {
        if (is_attn[size_t(L)]) {
            int tmp_rows = 0;
            bool tmp_c4d = false;
            uint32_t oc = 0u;
            (void)mi::detect_mil_layout(dir + "/L" + std::to_string(L) + "_in_" + fmt + ".mlmodelc",
                                        tmp_rows, tmp_c4d, &oc);
            if (oc > 0u) channels_[OUT_ATTN] = oc;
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

    rows_ = 0;
    bool is_c4d = false;
    (void)mi::detect_mil_layout(dir + "/L0_in_" + fmt + ".mlmodelc", rows_, is_c4d);
    if (!is_c4d || rows_ < 16 || rows_ > 1024)
        throw std::runtime_error("ANE pack " + dir + "/L0_in_" + fmt + ".mlmodelc: cannot read its rows");
    subs_ = std::max(1, (max_chunk + rows_ - 1) / rows_);
    if (subs_ > 8) throw std::runtime_error("ANE packs: too many sub-blocks per chunk");
    I.n_subs = subs_;

    // IO planes via shared mi::create_ane_io_plane (IOSurface-backed CVPixelBuffer + MLMultiArray + no-copy MTLBuffer).
    I.planes.resize(size_t(PLANES) * kSlots * size_t(subs_));
    for (int p = 0; p < PLANES; ++p) {
        if (channels_[p] == 0) continue;
        for (int s = 0; s < kSlots; ++s) {
            for (int b = 0; b < subs_; ++b) {
                mi::AneIoPlane& P = I.plane(p, s, b);
                P = mi::create_ane_io_plane(dev, rows_, static_cast<int>(channels_[p]),
                                            /*conv4d=*/true, /*want_texture=*/false, /*require_mtl_buffer=*/true);
                bytes_ += static_cast<uint64_t>(P.bytes_per_row) * channels_[p];
                if (b == 0 && s == 0) stride_[p] = static_cast<uint32_t>(P.bytes_per_row / 2u);
                else if (stride_[p] != P.bytes_per_row / 2u) throw std::runtime_error("ANE packs: IOSurface row strides differ");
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
                            I.fail("cannot load " + jb.path + ": " + mi::ane_ns_err_str(e));
                            return;
                        }
                        Impl::Pack& pk = *jb.dst;
                        pk.model = m;
                        pk.in_plane = jb.in_plane;
                        pk.out_plane = jb.out_plane;
                        pk.label = jb.label;
                        for (int s = 0; s < kSlots; ++s) {
                            for (int b = 0; b < subs_; ++b) {
                                MLFeatureValue* fv = [MLFeatureValue featureValueWithMultiArray:(MLMultiArray*)I.plane(pk.in_plane, s, b).multi_array];
                                pk.calls[s][b].prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : fv} error:&e];
                                if (pk.calls[s][b].prov == nil) {
                                    I.fail("feature provider for " + jb.path + ": " + mi::ane_ns_err_str(e));
                                    return;
                                }
                                MLPredictionOptions* o = [MLPredictionOptions new];
                                o.outputBackings = @{@"y" : (MLMultiArray*)I.plane(pk.out_plane, s, b).multi_array};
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
    for (const PackJob& jb : jobs) {
        std::error_code fec;
        const auto sz = std::filesystem::file_size(jb.path + "/weights/weight.bin", fec);
        if (!fec) bytes_ += static_cast<uint64_t>(sz);
    }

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
                            I.fail("warm-up of pack " + pk.label + " failed: " + mi::ane_ns_err_str(e));
                            return;
                        }
                        MLMultiArray* got = [r featureValueForName:@"y"].multiArrayValue;
                        if (!mi::same_backing_iosurface(got.pixelBuffer, I.plane(pk.out_plane, ws, wb).pixel_buffer)) {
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

id AneProj::buffer(Plane p, int slot, int sub) const { return impl_->plane(p, slot, sub).mtl_buffer; }
std::vector<id> AneProj::all_buffers() const {
    std::vector<id> out;
    for (const auto& P : impl_->planes)
        if (P.mtl_buffer != nil) out.push_back(P.mtl_buffer);
    return out;
}
id AneProj::gpu_event(int slot) const { return impl_->gpu_ev[slot]; }
id AneProj::ane_event(int slot) const { return impl_->ane_ev[slot]; }
uint64_t AneProj::next_gpu_value(int slot) { return impl_->gpu_val[slot].fetch_add(1, std::memory_order_acq_rel) + 1; }
uint64_t AneProj::next_ane_value(int slot) { return impl_->ane_val[slot].fetch_add(1, std::memory_order_acq_rel) + 1; }
bool AneProj::usable() const { return !impl_->poisoned.load(std::memory_order_acquire); }

std::string AneProj::take_error() {
    std::lock_guard<std::mutex> lk(impl_->err_mtx);
    std::string e;
    e.swap(impl_->err);
    return e;
}

void AneProj::release_waits() { impl_->release_waits(); }

std::function<void(bool, const std::string&)> AneProj::gpu_completion_hook() const {
    std::shared_ptr<Impl> I = impl_;
    return [I](bool gpu_error, const std::string& what) {
        if (!gpu_error) return;
        I->fail("GPU command buffer failed during ANE prefill: " + what);
        I->release_waits();
    };
}

void AneProj::abandon() {
    Impl& I = *impl_;
    // Cancel BEFORE raising gpu_ev so the queued listeners of this call skip their packs instead of running CoreML on
    // IOSurfaces a later call reuses. The epoch (not a flag) keeps packs submitted by later calls unaffected.
    I.epoch.fetch_add(1, std::memory_order_acq_rel);
    for (int s = 0; s < kSlots; ++s) I.raise(I.gpu_ev[s], I.gpu_val[s].load(std::memory_order_acquire));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (I.in_flight.load(std::memory_order_acquire) > 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (const int left = I.in_flight.load(std::memory_order_acquire); left > 0) {
        I.poisoned.store(true, std::memory_order_release);
        std::fprintf(stderr, "[qwen4] ANE: %d pack runs still in flight 30 s after a failed prefill; ANE prefill disabled\n", left);
    }
    I.release_waits();
    take_error();
}

void AneProj::ping() {
    Impl& I = *impl_;
    if (I.packs_in.empty() || I.poisoned.load(std::memory_order_acquire) || I.in_flight.load(std::memory_order_acquire) > 0)
        return;
    @autoreleasepool {
        Impl::Pack& pk = I.packs_in[0];
        NSError* e = nil;
        (void)[pk.model predictionFromFeatures:pk.calls[0][0].prov options:pk.calls[0][0].opts error:&e];
    }
}

void AneProj::submit(int layer, int slot, int n_subs, uint64_t wait, uint64_t signal, PackKind kind) {
    std::shared_ptr<Impl> I = impl_;
    if (I->poisoned.load(std::memory_order_acquire)) throw std::runtime_error("AneProj::submit: the ANE packs are disabled");
    auto& vec = (kind == PACK_IN) ? I->packs_in : ((kind == PACK_SH) ? I->packs_sh : I->packs_out);
    if (layer < 0 || size_t(layer) >= vec.size() || slot < 0 || slot >= kSlots || n_subs < 1 || n_subs > subs_)
        throw std::out_of_range("AneProj::submit: bad layer, kind, slot or sub-block count");
    if (wait == 0 || signal == 0 ||
        signal > I->ane_val[slot].load(std::memory_order_acquire) ||
        wait > I->gpu_val[slot].load(std::memory_order_acquire))
        throw std::logic_error("AneProj::submit: event values must come from next_gpu_value / next_ane_value");
    const uint64_t prev_w = I->last_sub_wait[slot].load(std::memory_order_acquire);
    const uint64_t prev_s = I->last_sub_sig[slot].load(std::memory_order_acquire);
    if (wait <= prev_w || signal <= prev_s)
        throw std::logic_error("AneProj::submit: event values must be strictly monotonic per slot");
    I->last_sub_wait[slot].store(wait, std::memory_order_release);
    I->last_sub_sig[slot].store(signal, std::memory_order_release);
    Impl::Pack* pk = &vec[size_t(layer)];
    id<MTLSharedEvent> done_ev = I->ane_ev[slot];
    const uint64_t ep = I->epoch.load(std::memory_order_acquire);
    I->in_flight.fetch_add(1, std::memory_order_acq_rel);
    @try {
        [I->gpu_ev[slot] notifyListener:I->listener atValue:wait block:^(id<MTLSharedEvent>, uint64_t) {
            auto stale = [&]() { return I->epoch.load(std::memory_order_acquire) != ep; };
            if (stale()) {
                I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
                I->raise(done_ev, signal);
                return;
            }
            auto left = std::make_shared<std::atomic<int>>(n_subs);
            auto finish_one = [I, left, done_ev, signal]() {
                if (left->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
                    I->raise(done_ev, signal);
                }
            };
            for (int b = 0; b < n_subs; ++b) {
                if (stale()) {
                    finish_one();
                    continue;
                }
                const Impl::Call& c = pk->calls[slot][b];
                void* want = I->plane(pk->out_plane, slot, b).pixel_buffer;
                @try {
                    [pk->model predictionFromFeatures:c.prov options:c.opts completionHandler:^(id<MLFeatureProvider> r, NSError* e) {
                        @try {
                            if (r == nil) I->fail(pk->label + " pack: " + mi::ane_ns_err_str(e));
                            else if (!mi::same_backing_iosurface([r featureValueForName:@"y"].multiArrayValue.pixelBuffer, want))
                                I->fail(pk->label + " pack: CoreML did not write into the output backing");
                        } @catch (NSException* ex) {
                            I->fail(pk->label + " pack exception: " + mi::ane_ns_ex_str(ex));
                        }
                        finish_one();
                    }];
                } @catch (NSException* ex) {
                    I->fail(pk->label + " pack submit exception: " + mi::ane_ns_ex_str(ex));
                    finish_one();
                }
            }
        }];
    } @catch (NSException* ex) {
        I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
        // Nothing will raise `signal` now: raise it here so a command buffer already waiting for it cannot hang.
        I->fail("AneProj::submit notifyListener exception");
        I->raise(done_ev, signal);
        throw std::runtime_error("AneProj::submit notifyListener exception: " +
                                 (ex.reason ? std::string([ex.reason UTF8String]) : std::string("NSException")));
    }
}

}  // namespace q4m
