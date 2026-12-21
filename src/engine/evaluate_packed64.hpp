/*
    Egaroucid Project

    @file evaluate_packed64.hpp
        Packed feature loads for scalar pattern evaluation
    @date 2026
    @license GPL-3.0-or-later
*/

#pragma once
#include <cstdint>
#include <cstring>
#include <utility>

// The first two legacy vectors already contain their offsets within each
// table segment. The other vectors pack two patterns per eight lanes.
template<size_t Lane, bool End>
inline int pattern_packed64_offset() {
#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
    int offset;
    const auto *offsets = End ? eval_lane_offset_mo_end_simd : eval_lane_offset_simd;
    std::memcpy(&offset, reinterpret_cast<const char *>(offsets) +
                        (Lane - (End ? 32 : 0)) * sizeof(offset), sizeof(offset));
    return offset;
#else
    if constexpr (Lane < 16) return 0;
    if constexpr (Lane < 24) return PATTERN6_START_IDX;
    if constexpr (Lane < 32) return PATTERN4_START_IDX;
    constexpr int group = int(Lane / 8) - 4;
    constexpr int pattern = 8 + 4 * (group / 2) + 2 * (1 - group % 2) + 1 - Lane % 8 / 4;
    return pattern_starts[pattern] - (End ? SHIFT_EVAL_MO_END : 0);
#endif
}

template<size_t Start, bool End, size_t... Lane>
inline int pattern_packed64_lanes(const int16_t *table, uint64_t packed, std::index_sequence<Lane...>) {
    return (0 + ... + table[pattern_packed64_offset<Start + Lane, End>() +
                            uint16_t(packed >> (16 * Lane))]);
}

template<size_t Start, bool End>
inline int pattern_packed64_quad(const int16_t *table, const Eval_features *features) {
    uint64_t packed;
    const auto *bytes = reinterpret_cast<const char *>(features);
    std::memcpy(&packed, bytes + Start * sizeof(uint16_t), sizeof(packed));
#if !defined(_MSC_VER)
    // Keep the full-width feature load when Clang or GCC schedules the lookups.
    asm("" : "+r"(packed));
#endif
    return pattern_packed64_lanes<Start, End>(table, packed, std::make_index_sequence<4>{});
}

template<bool End, size_t... Quad>
inline int pattern_packed64_sum(const int16_t *table, const Eval_features *features,
                                std::index_sequence<Quad...>) {
    constexpr size_t start = End ? 32 : 0;
    return (0 + ... + pattern_packed64_quad<start + 4 * Quad, End>(table, features));
}

// Keep the long scalar body out of the auto dispatch's gather path.
#if USE_PATTERN_EVAL_AUTO
    #ifdef _MSC_VER
        __declspec(noinline)
    #else
        [[gnu::noinline]]
    #endif
#endif
inline int calc_pattern_table_packed64(const int16_t *table, const Eval_features *features) {
    static_assert(N_PATTERN_FEATURES == 64);
    return pattern_packed64_sum<false>(table, features, std::make_index_sequence<16>{})
         - SIMD_EVAL_MAX_VALUE * N_PATTERN_FEATURES;
}

inline int calc_pattern_end_packed64(const Eval_features *features) {
    static_assert(N_PATTERN_FEATURES_MO_END == 16);
    return pattern_packed64_sum<true>(pattern_move_ordering_end_arr, features, std::make_index_sequence<4>{})
         - SIMD_EVAL_MAX_VALUE_MO_END * N_PATTERN_FEATURES_MO_END;
}
