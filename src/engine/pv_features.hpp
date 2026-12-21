// W6: shared pre-search feature schema. Values are parent-view discs unless
// named score (production ordering points), gap, flags, mobility or cost.
#pragma once
#if defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstdlib>

enum Pv_feature {
    PF_TT1, PF_TT2, PF_TT1_BEST, PF_TT1_GAP, PF_TT1_UNKNOWN,
    PF_TT1_100, PF_TT1_PRECISION, PF_MOBILITY, PF_POTENTIAL,
    PF_STATIC, PF_USE_TT, PF_TT_VALUE, PF_EXACT, PF_LOWER, PF_UPPER,
    PF_BOUND, PF_ENTRY_GAP, PF_ENTRY_100, PF_COST, PF_VALID, PF_BOTH,
    PF_ENTRY_MPC, PF_BOUND_ALPHA, PF_STATIC_ALPHA, PF_CURRENT,
    PF_NNUE, PF_NNUE_ALPHA,
    PF_S1, PF_S1_LOW, PF_S1_HIGH, PF_S1_ALPHA,
    PF_S2, PF_S2_LOW, PF_S2_HIGH, PF_S2_ALPHA,
    PF_S4, PF_S4_LOW, PF_S4_HIGH, PF_S4_ALPHA,
    PF_S6, PF_S6_LOW, PF_S6_HIGH, PF_S6_ALPHA, PF_COUNT
};
inline constexpr const char *pv_feature_names[PF_COUNT] = {
    "tt1","tt2","tt1_best","tt1_gap","tt1_unknown","tt1_100","tt1_precision",
    "mobility","potential","static","use_tt","tt_value","child_exact","child_lower",
    "child_upper","child_bound","child_gap","child_100","child_cost","child_valid",
    "child_both","child_mpc","bound_alpha","static_alpha","current_score","nnue","nnue_alpha",
    "s1","s1_low","s1_high","s1_alpha","s2","s2_low","s2_high","s2_alpha",
    "s4","s4_low","s4_high","s4_alpha","s6","s6_low","s6_high","s6_alpha"
};
using Pv_feature_vector = std::array<double, PF_COUNT>;
struct Pv_optional_groups { bool nnue = false; bool shallow[4] = {}; };
struct Pv_feature_cost { uint64_t nnue = 0, shallow[4] = {}; };
inline int pv_band(int d) { return d < 6 ? 0 : d < 8 ? 1 : d < 12 ? 2 : d < 16 ? 3 : d < 24 ? 4 : 5; }
inline double pv_discs(int v) { return double(v) / SEARCH_SCORE_SCALE; }
inline double pv_alpha_feature(double v, int a) { return std::clamp(v - pv_discs(a), -16.0, 16.0); }

// One function used by both logger and deployment. TT reads precede every
// optional probe; diagnostics and deployed probes use read-only TT alike.
inline void pv_fill_features(Search *parent, const Flip_value *list, int n, int depth,
    bool end, int alpha, int beta, const Tt_move_tuple &tt, Pv_optional_groups groups,
    Pv_feature_vector *out, Pv_feature_cost *cost) {
    Pv_diagnostic_scope readonly;
    Pv_auxiliary_scope auxiliary;
    Search shadow(&parent->board, parent->mpc_level, false, false);
    shadow.root_n_discs = parent->root_n_discs;
    shadow.move_ordering_policy = parent->move_ordering_policy;
    shadow.pv_extension_empties = PV_EXTENSION_DISABLED;
    const int d = pv_ordering_depth(parent, n, depth, end);
    const int a = -std::min(SEARCH_SCORE_MAX, beta + MOVE_ORDERING_VALUE_OFFSET_BETA);
    const int b = -std::max(-SEARCH_SCORE_MAX, alpha - MOVE_ORDERING_VALUE_OFFSET_ALPHA);
    bool searching = true;
    for (int i = 0; i < n; ++i) {
        auto &x = out[i]; x.fill(0);
        x[PF_TT1] = list[i].flip.pos == tt.moves[0]; x[PF_TT2] = list[i].flip.pos == tt.moves[1];
        x[PF_TT1_BEST] = x[PF_TT1] * (tt.kind == Tt_move_kind::BEST);
        x[PF_TT1_UNKNOWN] = x[PF_TT1] * (tt.move_depth < 0);
        x[PF_TT1_GAP] = x[PF_TT1] * (tt.move_depth < 0 ? 0 : std::clamp(tt.move_depth - depth, -10, 2));
        x[PF_TT1_100] = x[PF_TT1] * (tt.move_mpc == MPC_100_LEVEL);
        x[PF_TT1_PRECISION] = x[PF_TT1] * (tt.move_mpc >= parent->mpc_level);
        auto child = list[i];
        shadow.move(&child.flip);
        child.n_legal = shadow.board.get_legal();
        x[PF_MOBILITY] = MO_OFFSET_L_PM - get_weighted_n_moves(child.n_legal);
        x[PF_POTENTIAL] = MO_OFFSET_L_PM - get_potential_mobility(shadow.board.opponent, ~(shadow.board.player | shadow.board.opponent));
        // Exactly the current static ordering evaluator, independently of TT acceptance.
        const int stat = mid_evaluate_for_ordering(&shadow);
        x[PF_STATIC] = -pv_discs(stat); x[PF_STATIC_ALPHA] = pv_alpha_feature(x[PF_STATIC], alpha);
        int value = stat;
        const bool accepted = d >= MOVE_ORDERING_TT_REUSE_MIN_DEPTH &&
            get_move_ordering_tt_value(&shadow, shadow.board.hash(), d, a, b, &value);
        x[PF_USE_TT] = d > 0 && accepted;
        x[PF_TT_VALUE] = x[PF_USE_TT] ? -pv_discs(value) : 0;
        auto r = transposition_table.get_feature_record(&shadow, shadow.board.hash());
        x[PF_VALID] = r.valid;
        if (r.valid) {
            const bool exact = r.lower == r.upper;
            const bool lower = r.lower != -SEARCH_SCORE_MAX;
            const bool upper = r.upper != SEARCH_SCORE_MAX;
            x[PF_EXACT] = exact; x[PF_LOWER] = !exact && lower && !upper;
            x[PF_UPPER] = !exact && upper && !lower; x[PF_BOTH] = !exact && upper && lower;
            x[PF_BOUND] = -pv_discs(exact ? r.lower : lower && upper ? (r.lower + r.upper) / 2 : lower ? r.lower : upper ? r.upper : 0);
            x[PF_ENTRY_GAP] = std::clamp(r.depth - (depth - 1), -10, 2);
            x[PF_ENTRY_100] = r.mpc == MPC_100_LEVEL; x[PF_ENTRY_MPC] = r.mpc;
            x[PF_COST] = r.cost; x[PF_BOUND_ALPHA] = pv_alpha_feature(x[PF_BOUND], alpha);
        }
        // Preserve integer truncation used by move_evaluate, including scale 2/4.
        x[PF_CURRENT] = int(x[PF_MOBILITY]) * W_MOBILITY + (d >= 1 ? int(x[PF_POTENTIAL]) * W_POTENTIAL_MOBILITY : 0)
            + (SEARCH_SCORE_MAX - (d > 0 && accepted ? value : stat)) * (W_VALUE + d * W_VALUE_DEEP_ADDITIONAL) / SEARCH_SCORE_SCALE
            + (d > 0 && accepted ? W_TT_BONUS : 0);
        if (x[PF_TT1]) x[PF_CURRENT] = W_1ST_MOVE;
        else if (x[PF_TT2]) x[PF_CURRENT] = W_2ND_MOVE;
        for (int j = PF_NNUE; j < PF_COUNT; ++j) x[j] = std::numeric_limits<double>::quiet_NaN();
#ifdef EGAROUCID_NNUE
        if (groups.nnue) {
            // A full board has an exact terminal score; residual pattern phases
            // stop at 63 discs, so never index a fictitious phase 60 there.
            x[PF_NNUE] = -pv_discs(shadow.n_discs == HW2 ? search_score_from_disc(end_evaluate(&shadow.board))
                : mid_evaluate_nnue<SEARCH_SCORE_SCALE>(&shadow, INT_MIN, Nnue_lazy_site::diagnostic));
            x[PF_NNUE_ALPHA] = pv_alpha_feature(x[PF_NNUE], alpha); ++cost->nnue;
        }
#else
        if (groups.nnue) { std::cerr << "[FATAL] PV NNUE features require EGAROUCID_NNUE\n"; std::exit(1); }
#endif
        // W5 S signal: ordinary auxiliary model, disabled PV extension, MPC 74%.
        const auto policy = shadow.move_ordering_policy;
        shadow.move_ordering_policy.auxiliary_model = Move_ordering_model::ordinary;
        shadow.move_ordering_policy.auxiliary_max_depth = 0;
        const int ds[] = {1,2,4,6};
        for (int j = 0; j < 4; ++j) if (groups.shallow[j]) {
            const auto before = shadow.n_nodes;
            const int v = -pv_shallow_value(&shadow, a, b, ds[j], end, MPC_74_LEVEL, child.n_legal, &searching);
            cost->shallow[j] += shadow.n_nodes - before;
            const int k = PF_S1 + 4*j;
            if (v < -SEARCH_SCORE_MAX || v > SEARCH_SCORE_MAX) {
#ifdef EGAROUCID_PV_SCORED_DEBUG_NAN
                std::cerr << "[PVDEBUG] probe value out of range v " << v << " global_searching " << global_searching
                    << " node depth " << depth << " probe depth " << ds[j] << " end " << end << " child n_discs " << shadow.n_discs
                    << " window " << a << " " << b << " child legal " << child.n_legal << std::endl;
#endif
                continue;
            }
            x[k] = pv_discs(v); x[k+1] = v <= -b; x[k+2] = v >= -a;
            x[k+3] = pv_alpha_feature(x[k], alpha);
        }
        shadow.move_ordering_policy = policy;
        shadow.undo(&child.flip);
    }
}

struct Pv_scored_band {
    bool enabled = true;
    int min_depth = 2;
    Pv_optional_groups optional;
    std::array<double, PF_COUNT> weights = {};
    // Compatibility structure: retain historical integer score and TT priorities.
    // With zero weights and this flag true, gate 2 reproduces production order.
    bool current_order = false;
};
#ifdef EGAROUCID_PV_MO_SCORED
#ifndef EGAROUCID_PV_MO_SCORED_HEADER
#error "EGAROUCID_PV_MO_SCORED requires EGAROUCID_PV_MO_SCORED_HEADER"
#else
#include EGAROUCID_PV_MO_SCORED_HEADER
#endif
#ifndef EGAROUCID_PV_MO_SCORED_TTFIRST
#define EGAROUCID_PV_MO_SCORED_TTFIRST 0
#endif
#ifndef EGAROUCID_PV_MO_SCORED_TTFIRST_GAP
#define EGAROUCID_PV_MO_SCORED_TTFIRST_GAP 2
#endif
static_assert(EGAROUCID_PV_MO_SCORED_TTFIRST >= 0 && EGAROUCID_PV_MO_SCORED_TTFIRST <= 2);
inline const Pv_scored_band *pv_scored_config(int depth, bool end) {
    const auto &b = pv_scored_weights[int(end)][pv_band(depth)];
    return b.enabled && depth >= b.min_depth ? &b : nullptr;
}
inline bool pv_scored_tt_first(Search *s, int d, bool end, bool pv, int expected_move = MOVE_UNDEFINED) {
    if (!pv || !pv_scored_config(d,end)) return true;
#if EGAROUCID_PV_MO_SCORED_TTFIRST == 2
    return true;
#elif EGAROUCID_PV_MO_SCORED_TTFIRST == 0
    return false;
#else
    Tt_move_tuple t; transposition_table.get_move_tuple(&s->board,s->board.hash(),&t);
    return (expected_move == MOVE_UNDEFINED || t.moves[0] == expected_move)
        && t.kind == Tt_move_kind::BEST && t.move_depth >= d - EGAROUCID_PV_MO_SCORED_TTFIRST_GAP && t.move_mpc >= s->mpc_level;
#endif
}
#endif
#endif
