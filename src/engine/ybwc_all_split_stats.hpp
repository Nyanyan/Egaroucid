/*
    Egaroucid Project
    Optional counters for ALL-node early splitting.
    SPDX-License-Identifier: GPL-3.0-or-later
*/
#pragma once
#include <atomic>
#include <cstdint>
#include <iostream>
#include "setting.hpp"

#if EGAROUCID_YBWC_ALL_SPLIT_STATS
inline std::atomic<uint64_t> all_split_total_nws_visits{0};
inline std::atomic<uint64_t> all_split_nws_visits{0}, all_split_predictions{0};
inline std::atomic<uint64_t> all_split_count{0}, all_split_fail_high{0}, all_split_after_cut_nodes{0};
inline std::atomic<uint64_t> all_split_first_fail_high{0}, all_split_later_fail_high{0};
inline void all_split_reset_stats() {
    all_split_total_nws_visits = 0;
    all_split_nws_visits = 0;
    all_split_predictions = 0;
    all_split_count = 0;
    all_split_fail_high = 0;
    all_split_first_fail_high = 0;
    all_split_later_fail_high = 0;
    all_split_after_cut_nodes = 0;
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
}
#define ALL_SPLIT_COUNT_NWS_VISIT() all_split_total_nws_visits.fetch_add(1, std::memory_order_relaxed)
#else
#define ALL_SPLIT_COUNT_NWS_VISIT() ((void)0)
#endif
