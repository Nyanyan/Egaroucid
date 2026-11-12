/*
    Egaroucid Project
    Optional counters for ALL-node early splitting.
    SPDX-License-Identifier: GPL-3.0-or-later
*/
#pragma once
#include <atomic>
#include <cstdint>
#include <chrono>
#include <iostream>
#include "setting.hpp"

#if EGAROUCID_YBWC_ALL_SPLIT_STATS
inline std::atomic<uint64_t> all_split_total_nws_visits{0};
inline std::atomic<uint64_t> all_split_nws_visits{0}, all_split_predictions{0};
inline std::atomic<uint64_t> all_split_count{0}, all_split_fail_high{0}, all_split_after_cut_nodes{0};
inline std::atomic<uint64_t> all_split_first_fail_high{0}, all_split_later_fail_high{0};
inline std::atomic<uint64_t> ybwc_all_splits{0}, ybwc_all_fail_high{0}, ybwc_all_after_cut_split_sum{0};
inline std::atomic<uint64_t> ybwc_stats_root_nodes{0}, ybwc_stats_wasted_nodes{0};
inline std::atomic<uint64_t> ybwc_stats_legacy_tasks{0}, ybwc_stats_legacy_nodes{0};
inline std::atomic<uint64_t> ybwc_stats_cut_delay_moves{0}, ybwc_stats_cut_delay_high{0};
inline std::atomic<uint64_t> ybwc_stats_late_splits{0}, ybwc_stats_owner_elsewhere{0}, ybwc_stats_cap_joins{0};
inline std::atomic<uint64_t> ybwc_stats_elsewhere_move_max_ns{0};
inline std::atomic<int> ybwc_stats_unshared_pending{0};
// Event samples at pool-worker join attempts, not estimates of elapsed time.
// Exclusive categories: no pending, only unshared, joinable split, blocked split.
inline std::atomic<uint64_t> ybwc_stats_idle_samples[4]{};
class Ybwc_unshared_stats {
    bool pending_ = false;
public:
    void set_remaining(int n) {
        const bool pending = n > 0;
        if (pending != pending_) ybwc_stats_unshared_pending.fetch_add(pending ? 1 : -1, std::memory_order_relaxed);
        pending_ = pending;
    }
    ~Ybwc_unshared_stats() { set_remaining(0); }
};
inline void all_split_reset_stats() {
    all_split_total_nws_visits = 0;
    all_split_nws_visits = 0;
    all_split_predictions = 0;
    all_split_count = 0;
    all_split_fail_high = 0;
    all_split_first_fail_high = 0;
    all_split_later_fail_high = 0;
    all_split_after_cut_nodes = 0;
    ybwc_all_splits = 0;
    ybwc_all_fail_high = 0;
    ybwc_all_after_cut_split_sum = 0;
    ybwc_stats_root_nodes = 0;
    ybwc_stats_wasted_nodes = 0;
    ybwc_stats_legacy_tasks = 0;
    ybwc_stats_legacy_nodes = 0;
    ybwc_stats_cut_delay_moves = 0;
    ybwc_stats_cut_delay_high = 0;
    ybwc_stats_late_splits = 0; ybwc_stats_owner_elsewhere = 0; ybwc_stats_cap_joins = 0;
    ybwc_stats_elsewhere_move_max_ns = 0;
    for (auto &sample : ybwc_stats_idle_samples) sample = 0;
}
inline void all_split_print_stats() {
    std::cerr << "all_split_stats total_nws_visits " << all_split_total_nws_visits.load()
              << " ordered_nws_visits " << all_split_nws_visits.load()
              << " predicted_ordered_nws " << all_split_predictions.load()
              << " early_splits " << all_split_count.load()
              << " fail_high_splits " << all_split_fail_high.load()
              << " first_fail_high_splits " << all_split_first_fail_high.load()
              << " later_fail_high_splits " << all_split_later_fail_high.load()
              << " after_cut_nodes_split_sum " << all_split_after_cut_nodes.load() << std::endl;
    std::cerr << "ybwc_waste_stats all_splits " << ybwc_all_splits.load()
              << " fail_high_splits " << ybwc_all_fail_high.load()
              << " after_cut_nodes_split_sum " << ybwc_all_after_cut_split_sum.load()
              << " root_nodes " << ybwc_stats_root_nodes.load()
              << " wasted_nodes_unique " << ybwc_stats_wasted_nodes.load()
              << " legacy_tasks " << ybwc_stats_legacy_tasks.load()
              << " legacy_nodes " << ybwc_stats_legacy_nodes.load()
              << " cut_delay_moves " << ybwc_stats_cut_delay_moves.load()
              << " cut_delay_fail_high " << ybwc_stats_cut_delay_high.load() << std::endl;
    std::cerr << "ybwc_availability_stats late_splits " << ybwc_stats_late_splits.load()
              << " owner_elsewhere " << ybwc_stats_owner_elsewhere.load()
              << " cap_joins " << ybwc_stats_cap_joins.load()
              << " elsewhere_move_max_ns " << ybwc_stats_elsewhere_move_max_ns.load()
              << " sample_no_pending " << ybwc_stats_idle_samples[0].load()
              << " sample_unshared_only " << ybwc_stats_idle_samples[1].load()
              << " sample_joinable " << ybwc_stats_idle_samples[2].load()
              << " sample_blocked_split " << ybwc_stats_idle_samples[3].load() << std::endl;
}
#define ALL_SPLIT_COUNT_NWS_VISIT() all_split_total_nws_visits.fetch_add(1, std::memory_order_relaxed)
#else
#define ALL_SPLIT_COUNT_NWS_VISIT() ((void)0)
#endif
