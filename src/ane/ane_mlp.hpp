#pragma once

#include "metal_ctx.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mi {

// Runs the MLP layers on the ANE through CoreML and exchanges activations with the GPU through IOSurfaces.
//   - Each IO buffer is an IOSurface-backed CVPixelBuffer (0x4C303068, FP16) that CoreML uses as its MLMultiArray.
//     The GPU sees the same memory as:
//       (a) an MTLBuffer (newBufferWithBytesNoCopy on the page-aligned base address)
//       (b) an MTLTexture (R16Float view of the same IOSurface, the fallback)
//   - Asynchronous CoreML submission, optionally chained to GPU command buffers through an MTLSharedEvent
//   - Up to 1024 tokens per half in sub-blocks of block_rows(); the number of sub-blocks is fixed at construction
class AneMlpEngine {
public:
    static constexpr int MAX_SLOTS = 2;       // Half A (slot 0) and Half B (slot 1)
    static constexpr int MAX_SUBS  = 16;      // Array bound for sub-blocks per half (at most 4 at 256 rows: 4x256=1024)
    static constexpr int MAX_PIECES = 2;      // 1 (whole MLP) or 2 (halves)

    // ANE architecture string, e.g. "h13g" (M1), "h14g" (M2), "h15g" (M3), "h16g" (M4), "h17g" (M5). Empty if unknown.
    static std::string detect_ane_arch();

    AneMlpEngine(MetalContext& ctx, const std::string& models_dir, int num_layers,
                 int hidden_width = 5120, const std::string& tag = "auto",
                 bool defer_warmup = false, int max_half_tokens = 512);
    ~AneMlpEngine();

    AneMlpEngine(const AneMlpEngine&) = delete;
    AneMlpEngine& operator=(const AneMlpEngine&) = delete;

    // Runs one prediction per layer on a background thread, up to 4 in flight on distinct (slot, sub) IOSurfaces.
    void start_warmup_async();
    void wait_warmup();

    bool ready() const { return ready_; }
    int num_layers() const { return num_layers_; }
    int num_pieces() const { return num_pieces_; }
    int block_rows() const { return block_rows_; } // rows per dispatch, read from the L0 model.mil (256 if unreadable)
    int active_subs() const { return active_subs_; } // ceil(max_half_tokens / block_rows_), at most 1024 / block_rows_
    bool is_conv4d() const { return is_conv4d_; } // true for the 4D [1, C, 1, S] conv1x1 layout, false for 2D [S, C]
    int hidden_width() const { return hidden_width_; }
    int packed_width() const { return packed_width_; }
    double load_time_ms() const { return load_time_ms_; }
    const std::string& tag() const { return tag_; }
    const std::string& ane_arch() const { return ane_arch_; }

    // Metal textures over the ANE IOSurfaces, for callers that cannot use the MTLBuffer path.
    id input_texture(int slot, int sub) const;
    id output_texture(int slot, int sub, int piece = 0) const;

    // Metal buffers over the IOSurface memory (newBufferWithBytesNoCopy on IOSurfaceGetBaseAddress; the
    // deallocator releases the CVPixelBuffer). Returns nil if unavailable; check has_mtl_buffers().
    id input_mtl_buffer(int slot, int sub = 0) const;
    id output_mtl_buffer(int slot, int sub = 0, int piece = 0) const;
    bool has_mtl_buffers() const;

    // IOSurface row strides for indexing the MTLBuffer directly:
    //   conv4d=true:  elem(tok, ch) = buf[ch * row_stride_elems + tok]
    //   conv4d=false: elem(tok, ch) = buf[tok * row_stride_elems + ch]
    size_t input_bytes_per_row(int slot = 0, int sub = 0) const;
    size_t output_bytes_per_row(int slot = 0, int sub = 0, int piece = 0) const;
    size_t input_row_stride_elems(int slot = 0, int sub = 0) const;
    size_t output_row_stride_elems(int slot = 0, int sub = 0, int piece = 0) const;

    // SmoothQuant inv1 buffer (f32[hidden_width]) for a layer; nil if inv1 == 1.0 everywhere or the file is absent
    id inv1_buffer(int layer) const;

    // One MTLSharedEvent per slot, created once, for GPU <-> ANE chaining. The engine only raises its value.
    id shared_event(int slot) const;

    // Waits for earlier work on the slot, then submits n_subs sub-blocks asynchronously. No worker thread is used.
    void submit_slot(int layer, int slot, int n_subs);
    bool is_slot_done(int slot) const;
    void wait_slot(int slot);
    void drain_all_slots() noexcept;

    // GPU -> ANE -> GPU chaining through an MTLSharedEvent, with no CPU wait on the GPU command buffer:
    //   - If wait_val > 0 and shared_event != nil: an MTLSharedEventListener submits to the ANE once
    //     [gpu_cb encodeSignalEvent:shared_event value:wait_val] has fired.
    //   - On completion, error or cancel, shared_event.signaledValue is advanced to at least signal_val,
    //     which releases a command buffer on [next_cb encodeWaitForEvent:shared_event value:signal_val].
    //   - Use one monotonic MTLSharedEvent per slot (e.g. ane->shared_event(slot)).
    void submit_slot_async_event(int layer, int slot, int n_subs,
                                 id shared_event, uint64_t wait_val, uint64_t signal_val);

    // Error state of a slot without waiting for it, and cancellation of pending MTLSharedEvent waits.
    bool has_slot_error(int slot) const;
    std::string take_slot_error(int slot);
    void cancel_and_drain_slots() noexcept;

    // submit() is submit_slot(). wait() waits for the most recently submitted slot.
    void submit(int layer, int slot, int n_subs);
    void wait();

private:
    struct IoSurfaceBinding {
        void* pixel_buffer = nullptr; // CVPixelBufferRef
        id multi_array = nil;         // MLMultiArray*
        id mtl_texture = nil;         // id<MTLTexture> (R16Float view of the same IOSurface)
        id mtl_buffer = nil;          // id<MTLBuffer> (no-copy over IOSurfaceGetBaseAddress), nil if unavailable
        size_t bytes_per_row = 0;     // IOSurfaceGetBytesPerRow
        size_t buffer_bytes = 0;      // MTLBuffer length: IOSurfaceGetAllocSize rounded up to a page
    };

    struct PieceCall {
        id model = nil;    // MLModel*
        id provider = nil; // MLDictionaryFeatureProvider* (per slot & sub)
        id options = nil;  // MLPredictionOptions* (outputBackings set to the output IOSurface)
        id out_name = nil; // NSString* output feature name (for outputBackings verification)
    };

    struct LayerSlotSub {
        PieceCall pieces[MAX_PIECES];
    };

    struct LayerData {
        id models[MAX_PIECES] = {nil, nil};
        LayerSlotSub calls[MAX_SLOTS][MAX_SUBS];
        id inv1_buf = nil; // f32[hidden_width] or nil if all 1.0
    };

    struct PendingEventWait {
        uint64_t token = 0;
        id shared_event = nil; // id<MTLSharedEvent>
        uint64_t wait_val = 0;
        uint64_t signal_val = 0;
        std::function<void()> abort_pending;
    };

    MetalContext& ctx_;
    int num_layers_ = 0;
    int num_pieces_ = 1;
    int block_rows_ = 256;
    int active_subs_ = 2;
    bool is_conv4d_ = false;
    int hidden_width_ = 5120;
    int packed_width_ = 5184;
    std::string tag_;
    std::string ane_arch_;
    bool ready_ = false;
    double load_time_ms_ = 0.0;

    // IOSurface IO bindings, shared by all layers: [slot][sub] and [slot][sub][piece]
    IoSurfaceBinding in_io_[MAX_SLOTS][MAX_SUBS];
    IoSurfaceBinding out_io_[MAX_SLOTS][MAX_SUBS][MAX_PIECES];
    std::vector<LayerData> layers_;

    // Per-slot completion tracking for the asynchronous CoreML calls
    id grp_[MAX_SLOTS] = {nil, nil}; // dispatch_group_t under ARC
    id shared_ev_[MAX_SLOTS] = {nil, nil}; // id<MTLSharedEvent> under ARC
    id event_queue_ = nil;    // dispatch_queue_t (USER_INTERACTIVE concurrent)
    id event_listener_ = nil; // MTLSharedEventListener*
    std::atomic<int> slot_rem_[MAX_SLOTS];
    std::atomic<bool> slot_cancelled_[MAX_SLOTS];
    mutable std::mutex err_mtx_;
    std::string slot_err_[MAX_SLOTS];
    std::mutex event_sig_mtx_;
    std::mutex pending_mtx_;
    std::vector<PendingEventWait> pending_events_[MAX_SLOTS];
    std::atomic<uint64_t> next_pending_token_{1};
    int last_slot_ = 0;

    // Startup warmup thread
    std::thread warmup_thread_;
    bool warmup_started_ = false;
    std::string warmup_err_;

    IoSurfaceBinding create_iosurface_io(int seq_rows, int channels, bool conv4d);
    void destroy_iosurface_io(IoSurfaceBinding& b);
    void cleanup_iosurfaces() noexcept;
    void run_warmup_4deep();
    void signal_event_monotonic(id shared_event, uint64_t val) noexcept;
    void submit_wave_impl(int layer, int slot, int sub_begin, int n_subs,
                          id shared_event, uint64_t wait_val, uint64_t signal_val);
};

} // namespace mi
