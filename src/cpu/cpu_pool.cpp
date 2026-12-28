#include "xcal/cpu_pool.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>

#include "xcal/telemetry.hpp"

namespace xcal {

CpuThreadPool::~CpuThreadPool() {
    stop();
}

bool CpuThreadPool::start(bool pin_caller_to_cpu0) {
    if (running_) {
        return true;
    }

    if (pin_caller_to_cpu0) {
        if (!pin_current_thread(kCpuMasterCoreId)) {
            return false;
        }
    }

    const double ghz = calibrate_tsc_ghz(5);
    tsc_ghz_ = (ghz > 0.5 && ghz < 10.0) ? ghz : 3.5;
    // Keep workers in C0.1 WAITPKG _umwait for ~15 ms after each dispatch
    active_spin_cycles_ = static_cast<uint64_t>(tsc_ghz_ * 1.5e7);

    stop_flag_.store(false, std::memory_order_relaxed);
    job_seq_.store(0, std::memory_order_relaxed);
    next_tile_.store(0, std::memory_order_relaxed);
    done_workers_.store(kNumCpuPoolWorkers, std::memory_order_relaxed);
    sleeping_workers_.store(0, std::memory_order_relaxed);
    cur_seq_ = 0;
    dispatch_count_ = 0;
    in_flight_ = false;

    for (uint32_t i = 0; i < kNumCpuPoolWorkers; ++i) {
        stats_[i].tiles.store(0, std::memory_order_relaxed);
        stats_[i].ready.store(false, std::memory_order_relaxed);
    }

    for (uint32_t i = 0; i < kNumCpuPoolWorkers; ++i) {
        const int cpu_id = kCpuMoEWorkerCores[i];
        const bool is_p_core = (i < kNumCpuPoolPWorkers);
        threads_[i] = std::thread([this, i, cpu_id, is_p_core]() {
            worker_loop(i, cpu_id, is_p_core);
        });
    }

    for (uint32_t i = 0; i < kNumCpuPoolWorkers; ++i) {
        while (!stats_[i].ready.load(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
    }

    running_ = true;
    return true;
}

void CpuThreadPool::stop() noexcept {
    if (!running_) {
        return;
    }
    wait();
    stop_flag_.store(true, std::memory_order_seq_cst);
    wake_sleeping_workers();
    for (auto& t : threads_) {
        if (t.joinable()) {
            t.join();
        }
    }
    running_ = false;
    in_flight_ = false;
}

void CpuThreadPool::wake_sleeping_workers() noexcept {
    std::lock_guard<std::mutex> lk(sleep_mu_);
    sleep_cv_.notify_all();
}

void CpuThreadPool::dispatch_tiles_async(TileFn fn,
                                         void* ctx,
                                         uint32_t total_tiles,
                                         uint32_t e_core_tail_guard) noexcept {
    if (!running_ || fn == nullptr) {
        return;
    }
    if (in_flight_) {
        wait();
    }
    if (total_tiles == 0) {
        return;
    }

    tile_fn_ = fn;
    custom_fn_ = nullptr;
    job_ctx_ = ctx;
    total_tiles_ = total_tiles;
    e_tile_limit_ = (e_core_tail_guard > 0 && total_tiles > e_core_tail_guard)
                        ? (total_tiles - e_core_tail_guard)
                        : total_tiles;

    next_tile_.store(0, std::memory_order_relaxed);
    done_workers_.store(0, std::memory_order_relaxed);
    ++cur_seq_;
    ++dispatch_count_;
    in_flight_ = true;

    job_seq_.store(cur_seq_, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
        wake_sleeping_workers();
    }
}

void CpuThreadPool::dispatch_custom_async(CustomWorkerFn fn, void* ctx) noexcept {
    if (!running_ || fn == nullptr) {
        return;
    }
    if (in_flight_) {
        wait();
    }

    tile_fn_ = nullptr;
    custom_fn_ = fn;
    job_ctx_ = ctx;
    total_tiles_ = 0;
    e_tile_limit_ = 0;

    done_workers_.store(0, std::memory_order_relaxed);
    ++cur_seq_;
    ++dispatch_count_;
    in_flight_ = true;

    job_seq_.store(cur_seq_, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
        wake_sleeping_workers();
    }
}

void CpuThreadPool::wait() noexcept {
    if (!running_ || !in_flight_) {
        return;
    }
    while (done_workers_.load(std::memory_order_acquire) < kNumCpuPoolWorkers) {
#if defined(__x86_64__) && defined(__WAITPKG__)
        _umonitor(static_cast<void*>(&done_workers_));
        if (done_workers_.load(std::memory_order_acquire) >= kNumCpuPoolWorkers) {
            break;
        }
        _umwait(1, rdtsc_now() + 8192ULL);
#elif defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    in_flight_ = false;
}

void CpuThreadPool::reset_telemetry() noexcept {
    dispatch_count_ = 0;
    for (uint32_t i = 0; i < kNumCpuPoolWorkers; ++i) {
        stats_[i].tiles.store(0, std::memory_order_relaxed);
    }
}

CpuThreadPool::Telemetry CpuThreadPool::telemetry_snapshot() const noexcept {
    Telemetry out{};
    out.dispatches = dispatch_count_;
    for (uint32_t i = 0; i < kNumCpuPoolWorkers; ++i) {
        const uint64_t cnt = stats_[i].tiles.load(std::memory_order_relaxed);
        if (i < kNumCpuPoolPWorkers) {
            out.p_tiles_total += cnt;
        } else {
            out.e_tiles_total += cnt;
        }
    }
    return out;
}

void CpuThreadPool::worker_loop(uint32_t worker_idx, int cpu_id, bool is_p_core) noexcept {
    (void)pin_current_thread(cpu_id);
    stats_[worker_idx].ready.store(true, std::memory_order_release);

    uint64_t last_seq = 0;
    while (true) {
        const uint64_t spin_start = rdtsc_now();
        uint64_t seq = job_seq_.load(std::memory_order_acquire);

        while (seq == last_seq && !stop_flag_.load(std::memory_order_relaxed)) {
            if ((rdtsc_now() - spin_start) < active_spin_cycles_) {
#if defined(__x86_64__) && defined(__WAITPKG__)
                _umonitor(static_cast<void*>(&job_seq_));
                seq = job_seq_.load(std::memory_order_acquire);
                if (seq != last_seq || stop_flag_.load(std::memory_order_relaxed)) {
                    break;
                }
                _umwait(1, rdtsc_now() + 16384ULL);
#elif defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
                seq = job_seq_.load(std::memory_order_acquire);
            } else {
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                {
                    std::unique_lock<std::mutex> lk(sleep_mu_);
                    sleep_cv_.wait(lk, [&]() {
                        return job_seq_.load(std::memory_order_acquire) != last_seq ||
                               stop_flag_.load(std::memory_order_acquire);
                    });
                }
                sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                seq = job_seq_.load(std::memory_order_acquire);
                break;
            }
        }

        if (stop_flag_.load(std::memory_order_acquire) && seq == last_seq) {
            break;
        }

        last_seq = seq;

        if (custom_fn_ != nullptr) {
            custom_fn_(worker_idx, is_p_core, job_ctx_);
        } else if (tile_fn_ != nullptr) {
            uint64_t local_tiles = 0;
            const uint32_t total = total_tiles_;
            const uint32_t e_lim = e_tile_limit_;
            while (true) {
                if (!is_p_core && next_tile_.load(std::memory_order_relaxed) >= e_lim) {
                    break;
                }
                const uint32_t tile = next_tile_.fetch_add(1, std::memory_order_relaxed);
                if (tile >= total) {
                    break;
                }
                tile_fn_(tile, worker_idx, is_p_core, job_ctx_);
                ++local_tiles;
            }
            if (local_tiles > 0) {
                stats_[worker_idx].tiles.fetch_add(local_tiles, std::memory_order_relaxed);
            }
        }

        done_workers_.fetch_add(1, std::memory_order_release);
    }
}

}  // namespace xcal
