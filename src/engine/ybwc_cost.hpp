/* Egaroucid Project. Optional split-cost diagnostics. GPL-3.0-or-later. */
#pragma once
#include "setting.hpp"

#if EGAROUCID_YBWC_COST_STATS
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>

enum Ybwc_cost_kind { YBWC_COST_CREATE, YBWC_COST_SEED_COPY, YBWC_COST_HELPER_COPY,
    YBWC_COST_SCAN, YBWC_COST_WAKE_SLEEP, YBWC_COST_WAKE_ACTIVE, YBWC_COST_WAKE_SPIN,
    YBWC_COST_DISPATCH_COPY, YBWC_COST_SPIN, YBWC_COST_DISPATCH_EMPTY, YBWC_COST_N };
inline std::atomic<uint64_t> ybwc_cost_ns[YBWC_COST_N]{};
inline std::atomic<uint64_t> ybwc_cost_count[YBWC_COST_N]{};
inline std::atomic<uint64_t> ybwc_cost_splits{0};
inline std::atomic<uint64_t> ybwc_cost_search_bytes{0};
inline std::atomic<uint64_t> ybwc_cost_hist[2][65][17]{};
inline std::atomic<uint64_t> ybwc_cost_nodes[2][65]{};
// The pool sets this after a false predicate actually entered the condition
// wait operation (which can wake promptly). A ready predicate is not sleep.
// It stays set until the next task/admitted joiner, including its first scan.
inline thread_local bool ybwc_cost_slept = false;
inline thread_local bool ybwc_cost_spun = false;
inline uint64_t ybwc_cost_now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void ybwc_cost_add(Ybwc_cost_kind k, uint64_t ns) {
    ybwc_cost_ns[k].fetch_add(ns, std::memory_order_relaxed);
    ybwc_cost_count[k].fetch_add(1, std::memory_order_relaxed);
}
struct Ybwc_cost_timer {
    Ybwc_cost_kind kind;
    uint64_t start = ybwc_cost_now();
    bool active = true;
    explicit Ybwc_cost_timer(Ybwc_cost_kind k) : kind(k) {}
    void stop() { if (active) { const auto end = ybwc_cost_now(); active = false; ybwc_cost_add(kind, end - start); } }
    ~Ybwc_cost_timer() { stop(); }
};
inline void ybwc_cost_dispatch(uint64_t submitted) {
    ybwc_cost_add(ybwc_cost_slept ? YBWC_COST_WAKE_SLEEP :
        ybwc_cost_spun ? YBWC_COST_WAKE_SPIN : YBWC_COST_WAKE_ACTIVE,
        ybwc_cost_now() - submitted);
    ybwc_cost_slept = false;
    ybwc_cost_spun = false;
}
inline void ybwc_cost_subtree(bool end, int depth, uint64_t nodes) {
    int bucket = 0;
    for (auto n = nodes; n > 1 && bucket < 16; n >>= 1) ++bucket;
    depth = depth < 0 ? 0 : depth > 64 ? 64 : depth;
    ybwc_cost_hist[end][depth][bucket].fetch_add(1, std::memory_order_relaxed);
    ybwc_cost_nodes[end][depth].fetch_add(nodes, std::memory_order_relaxed);
}
inline void ybwc_cost_reset() {
    for (int k = 0; k < YBWC_COST_N; ++k) { ybwc_cost_ns[k] = 0; ybwc_cost_count[k] = 0; }
    ybwc_cost_splits = 0;
    for (int e = 0; e < 2; ++e) for (int d = 0; d < 65; ++d) {
        ybwc_cost_nodes[e][d] = 0;
        for (int b = 0; b < 17; ++b) ybwc_cost_hist[e][d][b] = 0;
    }
}
inline void ybwc_cost_print(double wall, int threads) {
    const char *names[] = {"create", "seed_copy", "helper_copy", "scan", "dispatch_sleep", "dispatch_active", "dispatch_spin", "dispatch_copy_subset", "spin_wait", "dispatch_no_move"};
    std::cerr << "ybwc_cost wall " << wall << " threads " << threads << " splits " << ybwc_cost_splits.load()
        << " search_bytes " << ybwc_cost_search_bytes.load() << '\n';
    for (int k = 0; k < YBWC_COST_N; ++k)
        std::cerr << "ybwc_cost_metric " << names[k] << " count " << ybwc_cost_count[k].load()
            << " ns " << ybwc_cost_ns[k].load() << '\n';
    uint64_t timer_sum = 0;
    for (int i = 0; i < 10000; ++i) { const auto start = ybwc_cost_now(); timer_sum += ybwc_cost_now() - start; }
    std::cerr << "ybwc_cost_clock pair_mean_ns " << timer_sum / 10000.0 << '\n';
    for (int e = 0; e < 2; ++e) for (int d = 0; d < 65; ++d) {
        uint64_t n = 0;
        for (int b = 0; b < 17; ++b) n += ybwc_cost_hist[e][d][b].load();
        if (!n) continue;
        std::cerr << "ybwc_cost_hist " << e << ' ' << d << " count " << n << " nodes " << ybwc_cost_nodes[e][d].load() << " bins";
        for (int b = 0; b < 17; ++b) std::cerr << ' ' << ybwc_cost_hist[e][d][b].load();
        std::cerr << '\n';
    }
}
#endif
