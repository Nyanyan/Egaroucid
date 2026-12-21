#pragma once
// Replace entries independently for [mid/end][2_6,6_8,8_12,12_16,16_24,24_inf].
// Fitted models set current_order=false, assign weights by PF_* index, enable
// only the optional groups they use, and choose min_depth. Zero weights with
// current_order=true reproduce TT1, TT2, historical score (use TTFIRST=2).
inline constexpr auto pv_scored_weights = [] {
    std::array<std::array<Pv_scored_band,6>,2> result{};
    for (auto &type : result) for (auto &b : type) b.current_order = true;
    return result;
}();
