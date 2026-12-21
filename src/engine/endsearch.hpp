/*
    Egaroucid Project

    @file endsearch.hpp
        Search near endgame
        last2/3/4 imported from Edax AVX, (C) 1998 - 2018 Richard Delorme, 2014 - 23 Toshihiko Okuhara
    @date 2021-2026
    @author Takuto Yamana
    @author Toshihiko Okuhara
    @license GPL-3.0-or-later
*/

#pragma once

#if USE_SIMD
#include "endsearch_last_simd.hpp"
#else
#include "endsearch_last_generic.hpp"
#endif
#include "endsearch_nws.hpp"

// For an integer disc score v_d:
// v_d * S <= alpha <=> v_d <= floor(alpha / S), and
// v_d * S >= alpha + 1 <=> v_d >= floor(alpha / S) + 1.
// Full windows similarly use floor(alpha / S), ceil(beta / S); last4 is
// called with that conversion in nega_scout_node.
inline int search_end_nws(Search *search, int alpha, End_nws_entry skipped, uint64_t legal,
    const Search_cancellation_context &cancellation) {
    if constexpr (SEARCH_SCORE_SCALE == 1) return nega_alpha_end_nws(search, alpha, skipped, legal, cancellation);
    const int value = nega_alpha_end_nws(search, score_floor_div(alpha), skipped, legal, cancellation);
    return value == SCORE_UNDEFINED ? SEARCH_SCORE_UNDEFINED : search_score_from_disc(value);
}
