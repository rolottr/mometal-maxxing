// System-wide Unified Memory Governor for Apple Silicon (16 GiB - 512 GiB Macs).
// Tracks Mach VM phys_footprint / swap / HOST_VM_INFO64, subscribes to DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,
// enforces RAM-tier staging/snapshot/residency budgets, and provides F_NOCACHE UBC hygiene helpers.
#pragma once

#include "vm_stats.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace mi {

enum class MemoryPressureLevel : uint8_t {
    NORMAL   = 0,
    WARN     = 1,
    CRITICAL = 2,
};

// Sets F_NOCACHE on large sequential file descriptors so checkpoint/pack writes and scans
// never evict hot MAP_SHARED safetensors or model.hwx weight pages from macOS UBC.
inline void set_fd_nocache(int fd) noexcept {
#if defined(__APPLE__) && defined(F_NOCACHE)
    if (fd >= 0) {
        (void)::fcntl(fd, F_NOCACHE, 1);
    }
#else
    (void)fd;
#endif
}

struct RamTierBudgets {
    uint64_t effective_ram_bytes = 0;
    size_t   micache_staging_bytes = 64ull << 20;  // 16 MiB (<=24 GiB) or 64 MiB (>24 GiB)
    size_t   snapshot_dirty_cap_bytes = 512ull << 20; // 0 / 256 / 512 / 960 MiB by tier
    size_t   residency_cap_bytes = 0;              // <= 0.72 * recommended_max_working_set
    size_t   prefetch_cap_bytes = 0;               // <= 0.65 * live available RAM
};

struct PleResidentDecision {
    bool allow = false;
    const char* reason = "ok";
};

// Safety gate for resident owned-buffer PLE (--ple-resident): requires >= 48 GiB total RAM,
// NORMAL macOS memory pressure, PLE footprint <= 30% of total RAM, and live available RAM headroom.
inline PleResidentDecision evaluate_ple_resident_budget(
    uint64_t ple_bytes,
    uint64_t total_ram_bytes,
    uint64_t available_ram_bytes,
    MemoryPressureLevel pressure,
    bool check_available = true) noexcept {
    constexpr uint64_t kMinTotalRamBytes  = 48ull << 30u;
    constexpr uint64_t kAvailReserveBytes = 2ull << 30u;
    constexpr uint64_t kAvailMinPleBytes  = 256ull << 20u;
    if (total_ram_bytes < kMinTotalRamBytes) {
        return {false, "total_ram_below_48gb"};
    }
    if (pressure >= MemoryPressureLevel::WARN) {
        return {false, pressure == MemoryPressureLevel::CRITICAL ? "pressure_critical" : "pressure_warn"};
    }
    const uint64_t max_ple_bytes = (total_ram_bytes / 10ull) * 3ull + ((total_ram_bytes % 10ull) * 3ull) / 10ull;
    if (ple_bytes > max_ple_bytes) {
        return {false, "exceeds_30pct_ram"};
    }
    if (check_available && available_ram_bytes > 0u && ple_bytes >= kAvailMinPleBytes) {
        if (ple_bytes > available_ram_bytes || (available_ram_bytes - ple_bytes) < kAvailReserveBytes) {
            return {false, "insufficient_available_ram"};
        }
    }
    return {true, "ok"};
}

class MemoryGovernor {
public:
    using ShedCallback = std::function<size_t(MemoryPressureLevel)>;

    static MemoryGovernor& instance() {
        static MemoryGovernor* g = new MemoryGovernor();
        return *g;
    }

    // Allows CI/tests to simulate 16/24/36/48 GiB Macs via MOMETAL_SIMULATE_RAM_GB.
    static uint64_t effective_total_ram_bytes() noexcept {
        if (const char* sim = std::getenv("MOMETAL_SIMULATE_RAM_GB")) {
            char* end = nullptr;
            const unsigned long long gb = std::strtoull(sim, &end, 10);
            if (end != sim && gb >= 8ull && gb <= 1024ull) {
                return static_cast<uint64_t>(gb) << 30u;
            }
        }
        const auto snap = vm::capture_snapshot();
        return snap.total_ram_bytes > 0 ? snap.total_ram_bytes : (32ull << 30u);
    }

    static RamTierBudgets compute_budgets(uint64_t recommended_max_ws = 0) noexcept {
        const auto snap = vm::capture_snapshot();
        const uint64_t ram = effective_total_ram_bytes();
        const uint64_t ram_gb = ram >> 30u;

        RamTierBudgets b{};
        b.effective_ram_bytes = ram;
        b.micache_staging_bytes = (ram_gb <= 24ull) ? (16ull << 20u) : (64ull << 20u);
        if (ram_gb <= 16ull) {
            b.snapshot_dirty_cap_bytes = 0u;
        } else if (ram_gb <= 24ull) {
            b.snapshot_dirty_cap_bytes = 256ull << 20u;
        } else if (ram_gb <= 48ull) {
            b.snapshot_dirty_cap_bytes = 512ull << 20u;
        } else {
            b.snapshot_dirty_cap_bytes = 960ull << 20u;
        }

        const uint64_t ws = (recommended_max_ws > 0) ? recommended_max_ws : (ram * 2u / 3u);
        b.residency_cap_bytes = static_cast<size_t>((ws * 72ull) / 100ull);
        const uint64_t avail = (snap.available_ram_bytes > 0) ? std::min(snap.available_ram_bytes, ram) : (ram / 2u);
        b.prefetch_cap_bytes = static_cast<size_t>((avail * 65ull) / 100ull);
        return b;
    }

    MemoryPressureLevel pressure() const noexcept {
        return static_cast<MemoryPressureLevel>(pressure_.load(std::memory_order_acquire));
    }

    // Registers an eviction/shedding callback (returns bytes reclaimed). Returns registration token ID.
    uint64_t register_shedder(ShedCallback cb) {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t id = ++next_id_;
        shedders_.push_back({id, std::move(cb)});
        return id;
    }

    void unregister_shedder(uint64_t id) {
        std::unique_lock<std::mutex> lk(mtx_);
        shedders_.erase(
            std::remove_if(shedders_.begin(), shedders_.end(), [id](const Entry& e) { return e.id == id; }),
            shedders_.end());
        // Wait for any in-flight trigger_shed() invocation on an async GCD queue to finish before
        // returning to the caller's destructor (prevents UAF on raw-`this` shedder captures).
        shed_cv_.wait(lk, [this]() { return active_sheds_ == 0u; });
    }

    // Proactively runs registered shedders if live available RAM is below `bytes_needed + reserve`.
    size_t ensure_headroom(size_t bytes_needed, MemoryPressureLevel min_level = MemoryPressureLevel::WARN) {
        const auto snap = vm::capture_snapshot();
        const uint64_t ram = effective_total_ram_bytes();
        const uint64_t reserve = std::min<uint64_t>(ram / 8u, 2ull << 30u);
        const bool tight = (snap.available_ram_bytes > 0) &&
                           (snap.available_ram_bytes < static_cast<uint64_t>(bytes_needed) + reserve);
        const MemoryPressureLevel cur = pressure();
        if (!tight && cur == MemoryPressureLevel::NORMAL) return 0;
        const MemoryPressureLevel lvl = (cur == MemoryPressureLevel::CRITICAL) ? MemoryPressureLevel::CRITICAL : min_level;
        return trigger_shed(lvl);
    }

    size_t trigger_shed(MemoryPressureLevel lvl) {
        std::vector<ShedCallback> cbs;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            ++active_sheds_;
            cbs.reserve(shedders_.size());
            for (const auto& e : shedders_) cbs.push_back(e.cb);
        }
        struct ActiveGuard {
            MemoryGovernor* self;
            ~ActiveGuard() {
                std::lock_guard<std::mutex> lk(self->mtx_);
                --self->active_sheds_;
                if (self->active_sheds_ == 0u) self->shed_cv_.notify_all();
            }
        } guard{this};
        size_t freed = 0;
        for (const auto& cb : cbs) {
            if (cb) freed += cb(lvl);
        }
        return freed;
    }

private:
    struct Entry {
        uint64_t id;
        ShedCallback cb;
    };

    MemoryGovernor() {
#if defined(__APPLE__)
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
        pressure_src_ = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
            DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
            q);
        if (pressure_src_) {
            dispatch_source_set_event_handler(pressure_src_, ^{
                const unsigned long flags = dispatch_source_get_data(pressure_src_);
                MemoryPressureLevel lvl = MemoryPressureLevel::NORMAL;
                if (flags & DISPATCH_MEMORYPRESSURE_CRITICAL) lvl = MemoryPressureLevel::CRITICAL;
                else if (flags & DISPATCH_MEMORYPRESSURE_WARN) lvl = MemoryPressureLevel::WARN;
                pressure_.store(static_cast<uint8_t>(lvl), std::memory_order_release);
                if (lvl != MemoryPressureLevel::NORMAL) {
                    (void)trigger_shed(lvl);
                }
            });
            dispatch_resume(pressure_src_);
        }
#endif
    }

    std::atomic<uint8_t> pressure_{0};
    std::mutex mtx_;
    std::condition_variable shed_cv_;
    size_t active_sheds_ = 0;
    uint64_t next_id_ = 0;
    std::vector<Entry> shedders_;
#if defined(__APPLE__)
    dispatch_source_t pressure_src_ = nullptr;
#endif
};

} // namespace mi
