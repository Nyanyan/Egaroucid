/* Optional lazy-NNUE diagnostics. All updates are private to the calling thread;
   reset/merge run only while the search workers are idle, at the -solve boundary. */
#pragma once
#include "setting.hpp"
#include "search_score.hpp"
#include "pv_context.hpp"

enum class Nnue_lazy_site { nws_leaf, other_leaf, depth0, mpc_d0, u, diagnostic, count };

#ifdef EGAROUCID_NNUE_LAZY_STATS
#if !defined(EGAROUCID_NNUE) || (defined(EGAROUCID_NNUE_SCOPE) && EGAROUCID_NNUE_SCOPE != 1)
#error "EGAROUCID_NNUE_LAZY_STATS requires EGAROUCID_NNUE at scope 1"
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <vector>

struct Nnue_lazy_stats {
    // 0: NWS leaves; 1: MPC depth 3-4; 2: MPC depth >= 5 (reference only).
    uint64_t nodes[3][22] = {};
    uint64_t changed[3][22] = {};
    uint64_t calls[static_cast<int>(Nnue_lazy_site::count)] = {};
};
inline std::mutex nnue_lazy_stats_mutex;
// The registry owns the counters, including those of workers that have exited.
inline std::vector<std::unique_ptr<Nnue_lazy_stats>> nnue_lazy_stats_threads;
inline Nnue_lazy_stats &nnue_lazy_stats_local() {
    thread_local Nnue_lazy_stats *local = [] {
        auto entry = std::make_unique<Nnue_lazy_stats>();
        auto *ptr = entry.get();
        std::lock_guard lock(nnue_lazy_stats_mutex);
        nnue_lazy_stats_threads.push_back(std::move(entry));
        return ptr;
    }();
    return *local;
}
inline void nnue_lazy_count(Nnue_lazy_site site) {
    PV_DIAGNOSTIC_READ_ONLY();
    ++nnue_lazy_stats_local().calls[static_cast<int>(site)];
}
inline void nnue_lazy_hist(int group, int distance, bool changed) {
    PV_DIAGNOSTIC_READ_ONLY();
    // Ceil to discs: bucket > integer C iff distance > C * SEARCH_SCORE_SCALE.
    const int bucket = std::min(21, (distance + SEARCH_SCORE_SCALE - 1) / SEARCH_SCORE_SCALE);
    auto &stats = nnue_lazy_stats_local();
    ++stats.nodes[group][bucket];
    stats.changed[group][bucket] += changed;
}
inline void nnue_lazy_stats_reset() {
    std::lock_guard lock(nnue_lazy_stats_mutex);
    for (auto &entry : nnue_lazy_stats_threads) *entry = {};
}
inline void nnue_lazy_stats_print() {
    Nnue_lazy_stats sum;
    std::lock_guard lock(nnue_lazy_stats_mutex);
    for (const auto &entry : nnue_lazy_stats_threads) {
        for (int g = 0; g < 3; ++g) for (int b = 0; b < 22; ++b) {
            sum.nodes[g][b] += entry->nodes[g][b];
            sum.changed[g][b] += entry->changed[g][b];
        }
        for (int s = 0; s < static_cast<int>(Nnue_lazy_site::count); ++s) sum.calls[s] += entry->calls[s];
    }
    const char *groups[] = {"leaf", "mpc34", "mpc5plus"};
    const char *sites[] = {"nws_leaf", "other_leaf", "depth0", "mpc_d0", "u", "diagnostic"};
    std::cerr << "lazy_stats begin 1 threads " << nnue_lazy_stats_threads.size() << '\n';
    for (int g = 0; g < 3; ++g) for (int b = 0; b < 22; ++b)
        std::cerr << "lazy_hist " << groups[g] << ' ' << b << ' ' << sum.nodes[g][b] << ' ' << sum.changed[g][b] << '\n';
    for (int s = 0; s < static_cast<int>(Nnue_lazy_site::count); ++s)
        std::cerr << "lazy_calls " << sites[s] << ' ' << sum.calls[s] << '\n';
    std::cerr << "lazy_stats end\n";
}
#else
inline void nnue_lazy_count(Nnue_lazy_site) {}
#endif
