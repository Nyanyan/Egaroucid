/*
    Egaroucid Project

    @file search_score.hpp
        Search value unit (#581)
    @date 2026
    @author Takuto Yamana
    @license GPL-3.0-or-later

    The tree search works on integers in 1/EGAROUCID_SCORE_SCALE discs (1, 2 or 4; default 1 = whole discs).
    Evaluations used as search values are rounded at that unit, exact scores and TT bounds are scaled, and the
    root functions (first_nega_scout_legal, first_nega_scout_analyze) take and return whole discs.
*/
#pragma once
#include <cstdint>
#include <type_traits>

#ifndef EGAROUCID_SCORE_SCALE
    #define EGAROUCID_SCORE_SCALE 1
#endif
constexpr int SEARCH_SCORE_SCALE = EGAROUCID_SCORE_SCALE;
static_assert(SEARCH_SCORE_SCALE == 1 || SEARCH_SCORE_SCALE == 2 || SEARCH_SCORE_SCALE == 4,
    "EGAROUCID_SCORE_SCALE must be 1, 2, or 4");
constexpr int SEARCH_SCORE_MAX = 64 * SEARCH_SCORE_SCALE;
constexpr int SEARCH_SCORE_INF = 127 * SEARCH_SCORE_SCALE;
constexpr int SEARCH_SCORE_UNDEFINED = -126 * SEARCH_SCORE_SCALE;
using Search_score_storage = std::conditional_t<SEARCH_SCORE_SCALE == 1, int8_t, int16_t>;

constexpr int score_floor_div(int value, int divisor = SEARCH_SCORE_SCALE) {
    return value / divisor - (value % divisor < 0);
}

constexpr int score_ceil_div(int value, int divisor = SEARCH_SCORE_SCALE) {
    return -score_floor_div(-value, divisor);
}

constexpr int search_score_from_disc(int value) {
    return value * SEARCH_SCORE_SCALE;
}

// Rounding at the public boundary is monotone, including negative halves.
constexpr int search_score_to_disc(int value) {
    return score_floor_div(value + SEARCH_SCORE_SCALE / 2);
}

constexpr int search_alpha_from_disc(int alpha) {
    return alpha * SEARCH_SCORE_SCALE + SEARCH_SCORE_SCALE - 1 - SEARCH_SCORE_SCALE / 2;
}

constexpr int search_beta_from_disc(int beta) {
    return beta * SEARCH_SCORE_SCALE - SEARCH_SCORE_SCALE / 2;
}

constexpr int search_score_even_floor(int value) {
    if constexpr (SEARCH_SCORE_SCALE == 1) return value - (value & 1);
    return score_floor_div(value, 2 * SEARCH_SCORE_SCALE) * (2 * SEARCH_SCORE_SCALE);
}

constexpr int search_score_even_ceil(int value) {
    if constexpr (SEARCH_SCORE_SCALE == 1) return value + (value & 1);
    return score_ceil_div(value, 2 * SEARCH_SCORE_SCALE) * (2 * SEARCH_SCORE_SCALE);
}
