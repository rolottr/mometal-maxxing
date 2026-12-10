#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>

#include "mtl4_bridge.hpp"
#include "metal_ctx.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__MAC_26_0)

namespace {

constexpr size_t kAddrTableMask = 4095u; // 4096-slot open-addressed buffer->gpuAddress cache

struct AddrSlot {
    const void* key = nullptr;
    uint64_t    addr = 0u;
};

using SetPso4Fn     = void (*)(id, SEL, id<MTLComputePipelineState>);
using SetAddr4Fn    = void (*)(id, SEL, MTLGPUAddress, NSUInteger);
using DispatchTg4Fn = void (*)(id, SEL, MTLSize, MTLSize);
using DispatchInd4Fn = void (*)(id, SEL, MTLGPUAddress, MTLSize);
using Barrier4Fn    = void (*)(id, SEL, MTLStages, MTLStages, MTL4VisibilityOptions);
using SigVal4Fn     = uint64_t (*)(id, SEL);

} // namespace

API_AVAILABLE(macos(26.0))
@interface MometalMtl4EncoderProxy : NSObject {
@public
    id<MTLDevice>                 _dev;
    id<MTL4ComputeCommandEncoder> _enc;
    id<MTL4ArgumentTable>         _argTab;
    id<MTLResidencySet>           _rset;
    id<MTLComputePipelineState>   _lastPso;
    uint64_t                      _boundAddr[32];
    BOOL                          _needsBarrier;
    uint8_t*                      _paramsCpu;
    uint64_t                      _paramsGpu;
    size_t                        _paramsCap;
    size_t                        _paramsCur;
    BOOL                          _rsetDirty;
    AddrSlot*                     _table;
    std::vector<id>*              _retained;

    SetPso4Fn      _fnSetPso;
    SetAddr4Fn     _fnSetAddr;
    DispatchTg4Fn  _fnDispatchTg;
    DispatchInd4Fn _fnDispatchInd;
    Barrier4Fn     _fnBarrier;
}
- (void)attachEncoder:(id<MTL4ComputeCommandEncoder>)enc
             argTable:(id<MTL4ArgumentTable>)argTab;
- (void)trackAllocSlow:(id<MTLAllocation>)alloc;
@end

API_AVAILABLE(macos(26.0))
static inline uint64_t resolve_buf_addr_inline(MometalMtl4EncoderProxy* p, id<MTLBuffer> buf) {
    if (buf == nil) return 0u;
    const void* k = (__bridge const void*)buf;
    const size_t h = (reinterpret_cast<uintptr_t>(k) >> 4) & kAddrTableMask;
    AddrSlot* const tab = p->_table;
    for (size_t probe = 0; probe <= kAddrTableMask; ++probe) {
        AddrSlot& sl = tab[(h + probe) & kAddrTableMask];
        if (sl.key == k) return sl.addr;
        if (sl.key == nullptr) {
            const uint64_t ga = [buf gpuAddress];
            sl.key = k;
            sl.addr = ga;
            p->_retained->push_back(buf);
            [p->_rset addAllocation:buf];
            p->_rsetDirty = YES;
            return ga;
        }
    }
    p->_retained->push_back(buf);
    [p->_rset addAllocation:buf];
    p->_rsetDirty = YES;
    return [buf gpuAddress];
}

@implementation MometalMtl4EncoderProxy

- (void)attachEncoder:(id<MTL4ComputeCommandEncoder>)enc
             argTable:(id<MTL4ArgumentTable>)argTab {
    _enc = enc;
    _argTab = argTab;
    _lastPso = nil;
    _needsBarrier = NO;
    for (int i = 0; i < 32; ++i) _boundAddr[i] = ~0ull;
    if (enc != nil) {
        NSObject* eobj = (NSObject*)enc;
        _fnSetPso      = reinterpret_cast<SetPso4Fn>([eobj methodForSelector:@selector(setComputePipelineState:)]);
        _fnDispatchTg  = reinterpret_cast<DispatchTg4Fn>(
            [eobj methodForSelector:@selector(dispatchThreadgroups:threadsPerThreadgroup:)]);
        _fnDispatchInd = reinterpret_cast<DispatchInd4Fn>(
            [eobj methodForSelector:@selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:)]);
        _fnBarrier     = reinterpret_cast<Barrier4Fn>(
            [eobj methodForSelector:@selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:)]);
        [enc setArgumentTable:argTab];
    }
    if (argTab != nil && _fnSetAddr == nullptr) {
        NSObject* aobj = (NSObject*)argTab;
        _fnSetAddr = reinterpret_cast<SetAddr4Fn>([aobj methodForSelector:@selector(setAddress:atIndex:)]);
    }
}

- (void)trackAllocSlow:(id<MTLAllocation>)alloc {
    if (alloc == nil) return;
    const void* k = (__bridge const void*)alloc;
    size_t h = (reinterpret_cast<uintptr_t>(k) >> 4) & kAddrTableMask;
    for (size_t probe = 0; probe <= kAddrTableMask; ++probe) {
        AddrSlot& sl = _table[(h + probe) & kAddrTableMask];
        if (sl.key == k) return;
        if (sl.key == nullptr) {
            sl.key = k;
            if ([alloc conformsToProtocol:@protocol(MTLBuffer)]) {
                sl.addr = [(id<MTLBuffer>)alloc gpuAddress];
            } else {
                sl.addr = 0u;
            }
            _retained->push_back(alloc);
            [_rset addAllocation:alloc];
            _rsetDirty = YES;
            return;
        }
    }
    // Table full fallback: still add to residency set.
    _retained->push_back(alloc);
    [_rset addAllocation:alloc];
    _rsetDirty = YES;
}

- (id<MTLDevice>)device {
    return _dev;
}

- (MTLDispatchType)dispatchType {
    return MTLDispatchTypeConcurrent;
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if (state == _lastPso) return;
    _lastPso = state;
    _fnSetPso(_enc, @selector(setComputePipelineState:), state);
}

- (void)setBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    const uint64_t addr = resolve_buf_addr_inline(self, buffer) + offset;
    if (index < 32u) {
        if (_boundAddr[index] == addr) return;
        _boundAddr[index] = addr;
    }
    _fnSetAddr(_argTab, @selector(setAddress:atIndex:), addr, index);
}

- (void)setBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
           offsets:(const NSUInteger [__nonnull])offsets
         withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        const uint64_t addr = resolve_buf_addr_inline(self, buffers[i]) + offsets[i];
        const NSUInteger slot = range.location + i;
        if (slot < 32u) {
            if (_boundAddr[slot] == addr) continue;
            _boundAddr[slot] = addr;
        }
        _fnSetAddr(_argTab, @selector(setAddress:atIndex:), addr, slot);
    }
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    // Rare path; unsupported without tracking previous base per slot.
    (void)offset;
    (void)index;
    throw std::logic_error("Mtl4EncoderProxy: setBufferOffset:atIndex: is not supported");
}

- (void)setBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    const size_t aligned = (static_cast<size_t>(length) + 15u) & ~size_t(15u);
    if (_paramsCur + aligned > _paramsCap) {
        throw std::runtime_error("Mtl4EncoderProxy: params ring overflow");
    }
    const size_t off = _paramsCur;
    _paramsCur += aligned;
    std::memcpy(_paramsCpu + off, bytes, length);
    const uint64_t addr = _paramsGpu + off;
    if (index < 32u) _boundAddr[index] = addr;
    _fnSetAddr(_argTab, @selector(setAddress:atIndex:), addr, index);
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    [_enc setThreadgroupMemoryLength:length atIndex:index];
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    _needsBarrier = YES;
    _fnDispatchTg(_enc, @selector(dispatchThreadgroups:threadsPerThreadgroup:),
                  threadgroupsPerGrid, threadsPerThreadgroup);
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid
  threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    _needsBarrier = YES;
    [_enc dispatchThreads:threadsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    _needsBarrier = YES;
    const uint64_t base = resolve_buf_addr_inline(self, indirectBuffer);
    _fnDispatchInd(_enc, @selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:),
                   base + indirectBufferOffset, threadsPerThreadgroup);
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    (void)scope;
    if (!_needsBarrier) return;
    _needsBarrier = NO;
    _fnBarrier(_enc, @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
               MTLStageDispatch, MTLStageDispatch, MTL4VisibilityOptionDevice);
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    (void)usage;
    [self trackAllocSlow:resource];
}

- (void)useResources:(const id<MTLResource> __nonnull [__nonnull])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage {
    (void)usage;
    for (NSUInteger i = 0; i < count; ++i) [self trackAllocSlow:resources[i]];
}

- (void)useHeap:(id<MTLHeap>)heap {
    [self trackAllocSlow:heap];
}

- (void)endEncoding {
    if (_enc != nil) {
        [_enc endEncoding];
        _enc = nil;
    }
}

@end

#endif // defined(__MAC_26_0)

namespace mi {

struct Mtl4Runner::Impl {
#if defined(__MAC_26_0)
    id<MTLDevice> dev = nil;
    id<MTL4CommandQueue> queue API_AVAILABLE(macos(26.0)) = nil;
    std::vector<id> allocs;
    std::vector<id> cbs;
    id<MTL4ArgumentTable> arg_tab API_AVAILABLE(macos(26.0)) = nil;
    id<MTLResidencySet> rset API_AVAILABLE(macos(15.0)) = nil;
    id<MTLBuffer> params_buf = nil;
    id<MTLSharedEvent> event = nil;
    SigVal4Fn fn_sig = nullptr;
    uint64_t event_val = 0u;
    MometalMtl4EncoderProxy* proxy API_AVAILABLE(macos(26.0)) = nil;
    std::vector<AddrSlot> addr_table;
    std::vector<id> retained_allocs;

    size_t cur_slot = 0;
    size_t used_slots = 0;
    bool cb_open = false;
    bool enc_open = false;
    bool in_frame = false;
    std::chrono::steady_clock::time_point first_commit_tp{};
    bool has_first_commit = false;

    // Feedback tracking for optional GPU timing (first start -> last end).
    std::atomic<uint32_t> fb_pending{0};
    std::atomic<uint64_t> fb_start_bits{0};
    std::atomic<uint64_t> fb_end_bits{0};
    std::atomic<bool>     fb_has_err{false};
#endif
};

Mtl4Runner::Mtl4Runner() = default;

Mtl4Runner::~Mtl4Runner() {
    shutdown();
}

void Mtl4Runner::shutdown() {
    if (!ready_ || !impl_) return;
    abort_frame();
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        if (impl_->rset != nil) {
            if (impl_->queue != nil) [impl_->queue removeResidencySet:impl_->rset];
            [impl_->rset removeAllAllocations];
            [impl_->rset commit];
            [impl_->rset endResidency];
            impl_->rset = nil;
        }
        impl_->queue = nil;
    }
#endif
    impl_.reset();
    ready_ = false;
}

bool Mtl4Runner::init(MetalContext& ctx, size_t max_split_cbs, size_t params_ring_bytes) {
    ready_ = false;
    const char* dis = std::getenv("MOMETAL_DISABLE_MTL4_QUEUE");
    if (dis != nullptr && std::string(dis) == "1") return false;
    if (!ctx.supports_metal4()) return false;

#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
            if (dev == nil) return false;

            auto I = std::make_unique<Impl>();
            I->dev = dev;
            I->queue = [dev newMTL4CommandQueue];
            if (I->queue == nil) return false;

            NSError* err = nil;
            MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
            rdesc.label = @"mometal.mtl4_runner";
            rdesc.initialCapacity = 512;
            I->rset = [dev newResidencySetWithDescriptor:rdesc error:&err];
            if (I->rset == nil) return false;
            [I->rset commit];
            [I->rset requestResidency];

            if (ctx.supports_residency_set()) {
                [I->queue addResidencySet:(id<MTLResidencySet>)ctx.residency_set()];
            }
            [I->queue addResidencySet:I->rset];

            const size_t n_slots = std::max<size_t>(1u, max_split_cbs);
            I->allocs.reserve(n_slots);
            I->cbs.reserve(n_slots);
            for (size_t s = 0; s < n_slots; ++s) {
                id<MTL4CommandAllocator> al = [dev newCommandAllocator];
                id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
                if (al == nil || cb == nil) return false;
                I->allocs.push_back(al);
                I->cbs.push_back(cb);
            }

            MTL4ArgumentTableDescriptor* atDesc = [MTL4ArgumentTableDescriptor new];
            atDesc.maxBufferBindCount = 31;
            I->arg_tab = [dev newArgumentTableWithDescriptor:atDesc error:&err];
            if (I->arg_tab == nil) return false;

            const size_t pbytes = std::max<size_t>(65536u, (params_ring_bytes + 4095u) & ~size_t(4095u));
            I->params_buf = [dev newBufferWithLength:pbytes options:MTLResourceStorageModeShared];
            if (I->params_buf == nil) return false;
            [I->rset addAllocation:I->params_buf];
            [I->rset commit];

            I->event = [dev newSharedEvent];
            if (I->event == nil) return false;
            I->fn_sig = reinterpret_cast<SigVal4Fn>([(NSObject*)I->event methodForSelector:@selector(signaledValue)]);

            I->addr_table.resize(kAddrTableMask + 1u);
            I->retained_allocs.reserve(512u);

            I->proxy = [MometalMtl4EncoderProxy new];
            I->proxy->_dev       = dev;
            I->proxy->_rset      = I->rset;
            I->proxy->_paramsCpu = static_cast<uint8_t*>([I->params_buf contents]);
            I->proxy->_paramsGpu = [I->params_buf gpuAddress];
            I->proxy->_paramsCap = pbytes;
            I->proxy->_paramsCur = 0u;
            I->proxy->_rsetDirty = NO;
            I->proxy->_table     = I->addr_table.data();
            I->proxy->_retained  = &I->retained_allocs;

            impl_ = std::move(I);
            ready_ = true;
            return true;
        }
    }
#else
    (void)ctx;
    (void)max_split_cbs;
    (void)params_ring_bytes;
#endif
    return false;
}

void Mtl4Runner::track_allocation(id alloc) {
#if defined(__MAC_26_0)
    if (!ready_ || alloc == nil) return;
    if (@available(macOS 26.0, *)) {
        [impl_->proxy trackAllocSlow:(id<MTLAllocation>)alloc];
    }
#else
    (void)alloc;
#endif
}

void Mtl4Runner::begin_frame() {
#if defined(__MAC_26_0)
    if (!ready_) throw std::logic_error("Mtl4Runner::begin_frame called when not ready");
    if (@available(macOS 26.0, *)) {
        Impl& I = *impl_;
        for (size_t s = 0; s < I.used_slots; ++s) {
            [(id<MTL4CommandAllocator>)I.allocs[s] reset];
        }
        I.cur_slot = 0;
        I.used_slots = 0;
        I.cb_open = false;
        I.enc_open = false;
        I.in_frame = true;
        I.has_first_commit = false;
        I.proxy->_paramsCur = 0u;
        I.fb_pending.store(0u, std::memory_order_relaxed);
        I.fb_start_bits.store(0u, std::memory_order_relaxed);
        I.fb_end_bits.store(0u, std::memory_order_relaxed);
        I.fb_has_err.store(false, std::memory_order_relaxed);
    }
#endif
}

id<MTLComputeCommandEncoder> Mtl4Runner::begin_compute_encoder() {
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        Impl& I = *impl_;
        if (I.cur_slot >= I.cbs.size()) {
            throw std::runtime_error("Mtl4Runner: exceeded max_split_cbs (" + std::to_string(I.cbs.size()) + ")");
        }
        id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)I.cbs[I.cur_slot];
        id<MTL4CommandAllocator> al = (id<MTL4CommandAllocator>)I.allocs[I.cur_slot];
        [cb beginCommandBufferWithAllocator:al];
        I.cb_open = true;
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (I.cur_slot > 0u) {
            // Serialize against prior split CB committed to the same MTL4CommandQueue.
            [enc barrierAfterQueueStages:MTLStageDispatch
                            beforeStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [I.proxy attachEncoder:enc argTable:I.arg_tab];
        I.enc_open = true;
        return reinterpret_cast<id<MTLComputeCommandEncoder>>(I.proxy);
    }
#endif
    return nil;
}

void Mtl4Runner::end_encoder_and_commit(bool record_gpu_time) {
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        Impl& I = *impl_;
        if (!I.cb_open) return;
        if (I.enc_open) {
            if (I.proxy->_enc != nil) {
                [I.proxy endEncoding];
            }
            I.enc_open = false;
        }
        if (I.proxy->_rsetDirty) {
            [I.rset commit];
            I.proxy->_rsetDirty = NO;
        }
        id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)I.cbs[I.cur_slot];
        [cb endCommandBuffer];
        I.cb_open = false;

        const id<MTL4CommandBuffer> arr[1] = {cb};
        if (!I.has_first_commit) {
            I.first_commit_tp = std::chrono::steady_clock::now();
            I.has_first_commit = true;
        }
        if (record_gpu_time) {
            I.fb_pending.fetch_add(1u, std::memory_order_acq_rel);
            Impl* ip = impl_.get();
            MTL4CommitOptions* copts = [MTL4CommitOptions new];
            [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                if (fb.error != nil) ip->fb_has_err.store(true, std::memory_order_release);
                double st = fb.GPUStartTime;
                double en = fb.GPUEndTime;
                uint64_t sb = 0, eb = 0;
                std::memcpy(&sb, &st, 8);
                std::memcpy(&eb, &en, 8);
                uint64_t cur_s = ip->fb_start_bits.load(std::memory_order_relaxed);
                while (cur_s == 0u || st < [&]() { double d; std::memcpy(&d, &cur_s, 8); return d; }()) {
                    if (ip->fb_start_bits.compare_exchange_weak(cur_s, sb, std::memory_order_relaxed)) break;
                }
                uint64_t cur_e = ip->fb_end_bits.load(std::memory_order_relaxed);
                while (cur_e == 0u || en > [&]() { double d; std::memcpy(&d, &cur_e, 8); return d; }()) {
                    if (ip->fb_end_bits.compare_exchange_weak(cur_e, eb, std::memory_order_relaxed)) break;
                }
                ip->fb_pending.fetch_sub(1u, std::memory_order_acq_rel);
            }];
            [I.queue commit:arr count:1 options:copts];
        } else {
            [I.queue commit:arr count:1];
        }
        ++I.cur_slot;
        if (I.cur_slot > I.used_slots) I.used_slots = I.cur_slot;
    }
#else
    (void)record_gpu_time;
#endif
}

double Mtl4Runner::wait_complete(bool low_latency_spin, bool want_gpu_ms) {
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        Impl& I = *impl_;
        if (!I.in_frame) return 0.0;
        const uint64_t want = ++I.event_val;
        [I.queue signalEvent:I.event value:want];

        static const bool power_save = []() {
            const char* ps = std::getenv("MOMETAL_POWER_SAVE_WAIT");
            return ps != nullptr && ps[0] != '\0' && ps[0] != '0';
        }();
        if (!low_latency_spin || power_save) {
            while (I.fn_sig(I.event, @selector(signaledValue)) < want) {
                usleep(50);
            }
        } else {
            const SigVal4Fn fn_sig = I.fn_sig;
            bool have_t0 = false;
            std::chrono::steady_clock::time_point t0{};
            uint32_t spins = 0;
            while (fn_sig(I.event, @selector(signaledValue)) < want) {
#if defined(__aarch64__)
                __builtin_arm_yield();
#endif
                if ((++spins & 4095u) == 0u) {
                    if (!have_t0) {
                        t0 = std::chrono::steady_clock::now();
                        have_t0 = true;
                    } else {
                        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
                        if (ms >= 25) {
                            usleep(50);
                        }
                    }
                }
            }
        }
        I.in_frame = false;
        if (want_gpu_ms) {
            while (I.fb_pending.load(std::memory_order_acquire) > 0u) {
#if defined(__aarch64__)
                __builtin_arm_yield();
#endif
            }
            if (I.fb_has_err.load(std::memory_order_acquire)) {
                throw std::runtime_error("Mtl4Runner: GPU execution error reported in MTL4CommitFeedback");
            }
            uint64_t sb = I.fb_start_bits.load(std::memory_order_relaxed);
            uint64_t eb = I.fb_end_bits.load(std::memory_order_relaxed);
            double st = 0.0, en = 0.0;
            std::memcpy(&st, &sb, 8);
            std::memcpy(&en, &eb, 8);
            return (en > st) ? (en - st) * 1000.0 : 0.0;
        }
        if (I.has_first_commit) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - I.first_commit_tp).count();
        }
        return 0.0;
    }
#else
    (void)low_latency_spin;
    (void)want_gpu_ms;
#endif
    return 0.0;
}

void Mtl4Runner::abort_frame() {
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        if (!ready_ || !impl_ || !impl_->in_frame) return;
        Impl& I = *impl_;
        if (I.enc_open) {
            [I.proxy endEncoding];
            I.enc_open = false;
        }
        if (I.cb_open) {
            [(id<MTL4CommandBuffer>)I.cbs[I.cur_slot] endCommandBuffer];
            I.cb_open = false;
        }
        if (I.cur_slot > 0u) {
            const uint64_t want = ++I.event_val;
            [I.queue signalEvent:I.event value:want];
            while (I.event.signaledValue < want) {
                usleep(100);
            }
        }
        while (I.fb_pending.load(std::memory_order_acquire) > 0u) {
            usleep(50);
        }
        I.in_frame = false;
    }
#endif
}

} // namespace mi
