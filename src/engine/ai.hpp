/*
    Egaroucid Project

    @file ai.hpp
        Main algorithm of Egaroucid
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

#pragma once
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_KEEP_OLD_MPC_STEP) && EGAROUCID_GGS3_KEEP_OLD_MPC_STEP
    static_assert(EGAROUCID_GGS3_KEEP_OLD_MPC_STEP == 1, "Keep-old MPC step must be 0 or 1");
    #ifndef EGAROUCID_GGS3_KEEP_OLD_MIN_N_EMPTY
        #define EGAROUCID_GGS3_KEEP_OLD_MIN_N_EMPTY 43
    #endif
    #ifndef EGAROUCID_GGS3_KEEP_OLD_MAX_N_EMPTY
        #define EGAROUCID_GGS3_KEEP_OLD_MAX_N_EMPTY 50
    #endif
    static_assert(EGAROUCID_GGS3_KEEP_OLD_MIN_N_EMPTY >= 0 &&
        EGAROUCID_GGS3_KEEP_OLD_MAX_N_EMPTY <= 60 &&
        EGAROUCID_GGS3_KEEP_OLD_MIN_N_EMPTY <= EGAROUCID_GGS3_KEEP_OLD_MAX_N_EMPTY);
#endif
#include <cmath>
#include <iostream>
#include <future>
#include <unordered_set>
#include <iomanip>
#include <sstream>
#include "level.hpp"
#include "setting.hpp"
#include "midsearch.hpp"
#ifndef NO_BOOK
#include "book.hpp"
#endif
#include "util.hpp"
#include "clogsearch.hpp"
#include "time_management.hpp"
#include "search_progress.hpp"

#if defined(EGAROUCID_LOOKAHEAD_PASS_FIX) && EGAROUCID_LOOKAHEAD_PASS_FIX
    #define EGAROUCID_LOOKAHEAD_PASS_FIX_ENABLED 1
#else
    #define EGAROUCID_LOOKAHEAD_PASS_FIX_ENABLED 0
#endif

#ifndef EGAROUCID_GGS3_S34_EXACT_CAP_MSEC
    #define EGAROUCID_GGS3_S34_EXACT_CAP_MSEC 0
#endif
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && EGAROUCID_GGS3_S34_EXACT_CAP_MSEC > 0
    #define EGAROUCID_GGS3_S34_EXACT_CAP_ENABLED 1
#else
    #define EGAROUCID_GGS3_S34_EXACT_CAP_ENABLED 0
#endif

#ifndef EGAROUCID_GGS3_E45_STEP98
    #define EGAROUCID_GGS3_E45_STEP98 0
#endif
#if EGAROUCID_GGS3_E45_STEP98 != 0 && EGAROUCID_GGS3_E45_STEP98 != 1
    #error "E45 step98 must be 0 or 1"
#endif
#if EGAROUCID_GGS3_E45_STEP98 && defined(EGAROUCID_GGS3_MPC_CAP_SHIFT) && EGAROUCID_GGS3_MPC_CAP_SHIFT
    #error "E45 step98 cannot be combined with the broad GGS3 MPC cap shift"
#endif
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && EGAROUCID_GGS3_E45_STEP98
    #define EGAROUCID_GGS3_E45_STEP98_ENABLED 1
#else
    #define EGAROUCID_GGS3_E45_STEP98_ENABLED 0
#endif

constexpr int AI_TYPE_BOOK = 1000;

constexpr int IDSEARCH_ENDSEARCH_PRESEARCH_OFFSET = 8;
constexpr int IDSEARCH_ENDSEARCH_PRESEARCH_OFFSET_TIMELIMIT = 8;
constexpr int PONDER_ENDSEARCH_PRESEARCH_OFFSET_TIMELIMIT = 4;

// Root endgame selectivity limits for the 3-minute GGS profile only.
// B1. Cap root iterations only. Descendants inherit the root level.
constexpr int GGS3_EXACT_MAX_EMPTIES = 35;
constexpr uint_fast8_t ai_endgame_max_mpc_level(int n_empties) {
    return IS_GGS_3MIN && n_empties > GGS3_EXACT_MAX_EMPTIES ? MPC_9999_LEVEL : MPC_100_LEVEL;
}

// The 3-minute profile uses only one of 99.99% and 100% at each root.
// Other builds must honor either level, including explicit -depthprobrange requests.
constexpr uint_fast8_t ai_endgame_root_mpc_level(int n_empties, uint_fast8_t level) {
    return IS_GGS_3MIN && level >= MPC_9999_LEVEL ? ai_endgame_max_mpc_level(n_empties) : level;
}

constexpr uint_fast8_t ai_endgame_next_mpc_level(int n_empties, uint_fast8_t level) {
    // Scheduled searches skip 99.99% in short endgames.
    return n_empties <= GGS3_EXACT_MAX_EMPTIES && level == MPC_999_LEVEL ? MPC_100_LEVEL : level + 1;
}

constexpr bool ai_endgame_mpc_level_allowed(int n_empties, uint_fast8_t mpc_level) {
    return mpc_level < N_SELECTIVITY_LEVEL && ai_endgame_root_mpc_level(n_empties, mpc_level) == mpc_level;
}

// Start selective endgame search while enough of the move budget remains.
// Keep this externally overridable for an otherwise identical A/B control.
#ifndef EGAROUCID_EARLY_ENDGAME_SCHEDULE
    #define EGAROUCID_EARLY_ENDGAME_SCHEDULE 1
#endif
static_assert(
    EGAROUCID_EARLY_ENDGAME_SCHEDULE == 0 ||
    EGAROUCID_EARLY_ENDGAME_SCHEDULE == 1
);
constexpr int AI_TL_EARLY_ENDGAME_MIN_N_EMPTY = 38;
constexpr int AI_TL_EARLY_ENDGAME_MAX_N_EMPTY = 44;
constexpr int AI_TL_EARLY_ENDGAME_FIXED_DEPTH = 30;
constexpr uint64_t AI_TL_EARLY_ENDGAME_MIN_RESERVE_MSEC = 4500ULL;
constexpr uint64_t AI_TL_EARLY_ENDGAME_RESERVE_PERCENT = 55ULL;

// X1 experiments: the default build keeps the original search and move rule.
#ifndef EGAROUCID_TL_KEEP_MID_UNTIL_88
    #define EGAROUCID_TL_KEEP_MID_UNTIL_88 0
#endif
#ifndef EGAROUCID_TL_PREDICT_FIRST_ENDGAME
    #define EGAROUCID_TL_PREDICT_FIRST_ENDGAME 0
#endif
static_assert(EGAROUCID_TL_KEEP_MID_UNTIL_88 == 0 || EGAROUCID_TL_KEEP_MID_UNTIL_88 == 1);
static_assert(EGAROUCID_TL_PREDICT_FIRST_ENDGAME == 0 || EGAROUCID_TL_PREDICT_FIRST_ENDGAME == 1);

constexpr int PONDER_START_SELFPLAY_DEPTH = 17;
constexpr double PONDER_UCB_COE = 0.6;
#if IS_GGS_TOURNAMENT
constexpr bool PONDER_USE_SELFPLAY = false;
#else
constexpr bool PONDER_USE_SELFPLAY = true;
#endif
// Ponder children with at least PONDER_MAIN_SCHEDULE_MIN_N_EMPTY empties one
// main-search iteration per visit (ai_ponder_main_schedule) instead of by
// level, so the main search can reuse the TT bounds at the MPC it needs.
// Tournament builds only; on by default for the 3-minute profile, where it was
// measured (reports/20261007_1_ggs_ponder_schedule_replay.md).
#ifndef EGAROUCID_PONDER_MAIN_SCHEDULE
    #define EGAROUCID_PONDER_MAIN_SCHEDULE IS_GGS_3MIN
#endif
static_assert(
    EGAROUCID_PONDER_MAIN_SCHEDULE == 0 ||
    EGAROUCID_PONDER_MAIN_SCHEDULE == 1
);
#if EGAROUCID_PONDER_MAIN_SCHEDULE && IS_GGS_TOURNAMENT
constexpr bool PONDER_USE_MAIN_SCHEDULE = true;
#else
constexpr bool PONDER_USE_MAIN_SCHEDULE = false;
#endif
constexpr int PONDER_MAIN_SCHEDULE_MIN_N_EMPTY = 36;

// Choose main-schedule Ponder children by the contender rules of
// ponder_focus.hpp instead of UCB: near-best moves (within the margin in
// discs at the same stage) advance together, others wait. On by default for
// the 3-minute profile with a 1-disc margin, the setting measured as ahead of
// UCB (reports/20261007_4_ggs_focused_ponder_replay.md). The 1-minute main
// search switches to the endgame earlier than the schedule, so it stays off.
#ifndef EGAROUCID_PONDER_FOCUS
    #define EGAROUCID_PONDER_FOCUS IS_GGS_3MIN
#endif
#ifndef EGAROUCID_PONDER_FOCUS_MARGIN
    #define EGAROUCID_PONDER_FOCUS_MARGIN 1
#endif
#ifndef EGAROUCID_PONDER_VISIT_LOG
    #define EGAROUCID_PONDER_VISIT_LOG 0
#endif
static_assert(EGAROUCID_PONDER_FOCUS == 0 || EGAROUCID_PONDER_FOCUS == 1);
static_assert(EGAROUCID_PONDER_FOCUS_MARGIN >= 0);
static_assert(EGAROUCID_PONDER_VISIT_LOG == 0 || EGAROUCID_PONDER_VISIT_LOG == 1);
#if EGAROUCID_PONDER_FOCUS
#include "ponder_focus.hpp"
#endif

constexpr int AI_TL_EARLY_BREAK_THRESHOLD = 5;
#if IS_GGS_TOURNAMENT
constexpr bool AI_TL_USE_EARLY_BREAK = false;
#else
constexpr bool AI_TL_USE_EARLY_BREAK = true;
#endif
constexpr int AI_TL_MID_VERIFY_MIN_DEPTH = 26;
#if IS_GGS_TOURNAMENT
    #ifndef GGS_TOURNAMENT_MID_VERIFY_93_MIN_DEPTH
        #define GGS_TOURNAMENT_MID_VERIFY_93_MIN_DEPTH 30
    #endif
constexpr int AI_TL_GGS_MID_VERIFY_93_MIN_DEPTH = GGS_TOURNAMENT_MID_VERIFY_93_MIN_DEPTH;
#endif
constexpr int AI_TL_EARLY_BREAK_VERIFY_MIN_DEPTH = 29;
#if IS_GGS_TOURNAMENT
    #ifndef GGS_TOURNAMENT_POLICY_CHANGE_VERIFY_MIN_DEPTH
        #define GGS_TOURNAMENT_POLICY_CHANGE_VERIFY_MIN_DEPTH 28
    #endif
constexpr int AI_TL_POLICY_CHANGE_VERIFY_MIN_DEPTH = GGS_TOURNAMENT_POLICY_CHANGE_VERIFY_MIN_DEPTH;
    #ifndef GGS_TOURNAMENT_ENDGAME_INITIAL_MPC_LEVEL
        #define GGS_TOURNAMENT_ENDGAME_INITIAL_MPC_LEVEL MPC_74_LEVEL
    #endif
constexpr int AI_TL_ENDGAME_INITIAL_MPC_LEVEL = GGS_TOURNAMENT_ENDGAME_INITIAL_MPC_LEVEL;
    #ifndef GGS_TOURNAMENT_VERIFY_TIMEOUT_KEEP_MARGIN
        #define GGS_TOURNAMENT_VERIFY_TIMEOUT_KEEP_MARGIN 2
    #endif
constexpr int AI_TL_VERIFY_TIMEOUT_KEEP_MARGIN = GGS_TOURNAMENT_VERIFY_TIMEOUT_KEEP_MARGIN;
constexpr int AI_TL_GGS_VERIFY_TIMEOUT_KEEP_MIN_PROBABILITY = 88;
constexpr uint64_t AI_TL_GGS_VERIFY_TIMEOUT_LOW_CONF_KEEP_MAX_TIME = 14000ULL;
#else
constexpr int AI_TL_POLICY_CHANGE_VERIFY_MIN_DEPTH = 24;
constexpr int AI_TL_ENDGAME_INITIAL_MPC_LEVEL = MPC_74_LEVEL;
constexpr int AI_TL_VERIFY_TIMEOUT_KEEP_MARGIN = 0;
#endif
constexpr uint_fast8_t AI_TL_POLICY_CHANGE_VERIFY_MPC_LEVEL = MPC_93_LEVEL;
#if IS_GGS_TOURNAMENT
constexpr uint64_t AI_TL_GGS_POLICY_CHANGE_VERIFY_MAX_TIME = 9000ULL;
constexpr double AI_TL_GGS_POLICY_CHANGE_VERIFY_TIME_COE = 0.40;
constexpr int AI_TL_GGS_HIGH_CONF_STICK_MIN_N_EMPTY = 29;
constexpr int AI_TL_GGS_HIGH_CONF_STICK_MAX_N_EMPTY = 48;
constexpr int AI_TL_GGS_HIGH_CONF_STICK_MIN_DEPTH = 25;
constexpr int AI_TL_GGS_HIGH_CONF_STICK_MIN_PREV_PROBABILITY = 88;
constexpr int AI_TL_GGS_HIGH_CONF_STICK_MAX_GAIN = 2;
constexpr int AI_TL_GGS_EARLY_PAIR_EXACT_MIN_PREVIOUS_PROBABILITY = 88;
constexpr uint64_t AI_TL_GGS_EARLY_PAIR_EXACT_MIN_REMAINING_TIME = 700ULL;
constexpr uint64_t AI_TL_GGS_EARLY_PAIR_EXACT_MIN_BUDGET = 300ULL;
constexpr uint64_t AI_TL_GGS_EARLY_PAIR_EXACT_MIN_FALLBACK_RESERVE = 350ULL;
constexpr uint64_t AI_TL_GGS_EARLY_PAIR_EXACT_FALLBACK_OVERHEAD = 100ULL;
constexpr int AI_TL_GGS_EARLY_PAIR_EXACT_BUDGET_PERCENT = 45;
#ifndef EGAROUCID_GGS_EARLY_PAIR_EXACT_NWS
    #define EGAROUCID_GGS_EARLY_PAIR_EXACT_NWS 1
#endif
constexpr bool AI_TL_GGS_EARLY_PAIR_EXACT_NWS_ENABLED = EGAROUCID_GGS_EARLY_PAIR_EXACT_NWS != 0;
constexpr int AI_TL_GGS_EARLY_PAIR_PROVED_NONE = 0;
constexpr int AI_TL_GGS_EARLY_PAIR_PROVED_DRAW = 1;
constexpr int AI_TL_GGS_EARLY_PAIR_PROVED_WIN = 2;
// Pair-outcome NWS stops once the match result is proven and leaves the exact
// value unknown. At 28 empties or fewer the complete search fits the budget,
// so solve the position exactly instead.
constexpr int AI_TL_GGS_PAIR_OUTCOME_NWS_MIN_N_EMPTY = 29;
// Temporarily disable match-boundary revalidation for GGS tournament play.
// Keep the implementation available so it can be re-enabled after evaluation.
constexpr bool AI_TL_GGS_MATCH_REVALIDATION_ENABLED = false;
constexpr int AI_TL_GGS_MATCH_REVALIDATE_MIN_N_EMPTY = 36;
constexpr int AI_TL_GGS_MATCH_REVALIDATE_MAX_N_EMPTY = 48;
constexpr uint64_t AI_TL_GGS_MATCH_REVALIDATE_MIN_REMAINING_TIME = 25000ULL;
constexpr uint64_t AI_TL_GGS_MATCH_REVALIDATE_MIN_TIME_LIMIT = 700ULL;
constexpr uint64_t AI_TL_GGS_MATCH_REVALIDATE_MAX_TIME_LIMIT = 1800ULL;
constexpr double AI_TL_GGS_MATCH_REVALIDATE_RESERVE_COE = 0.30;
constexpr int AI_TL_GGS_MATCH_REVALIDATE_RECENT_ITERATIONS = 4;
constexpr int AI_TL_GGS_MATCH_REVALIDATE_MIN_POLICY_CHANGES = 2;
constexpr int AI_TL_GGS_MATCH_REVALIDATE_BOUNDARY_PRECHECK_MARGIN = 4;
constexpr int AI_TL_GGS_MATCH_REVALIDATE_SCREENING_MIN_DEPTH = 18;
constexpr int AI_TL_GGS_MATCH_REVALIDATE_MIN_DECISION_DEPTH = 20;
constexpr int AI_TL_GGS_MATCH_REVALIDATE_DEPTH_BACKOFF = 8;
#ifndef EGAROUCID_GGS_MATCH_REVALIDATE_SWITCH_MARGIN
    // The bounded 88/93% revalidation can be noisy at a one-disc separation.
    // Keep two discs in tournament builds; the override is only for the
    // controlled comparison with the earlier one-disc rule.
    #define EGAROUCID_GGS_MATCH_REVALIDATE_SWITCH_MARGIN 2
#endif
static_assert(EGAROUCID_GGS_MATCH_REVALIDATE_SWITCH_MARGIN >= 1);
constexpr int AI_TL_GGS_MATCH_REVALIDATE_SWITCH_MARGIN = EGAROUCID_GGS_MATCH_REVALIDATE_SWITCH_MARGIN;
#endif

constexpr double AI_TL_ADDITIONAL_SEARCH_THRESHOLD = 1.5;
#if IS_GGS_TOURNAMENT
constexpr int AI_TL_ADDITIONAL_SELFPLAY_BALANCED_PASSES = 2;
#else
constexpr int AI_TL_ADDITIONAL_SELFPLAY_BALANCED_PASSES = 1;
#endif

struct AI_Time_Limit_Match_Context {
    bool has_pair_result;
    bool pair_value_is_proven;
    int pair_value;
    uint64_t real_remaining_time_msec;
    // Empty squares of the game's start position: the first own moves get the first-move shares of the time
    // allocation at this count and one less (GGS s8r14 games start at 50; FlipSight passes each leg's start,
    // 0 when unknown, which disables those shares).
    int initial_n_empties;

    AI_Time_Limit_Match_Context()
        : has_pair_result(false), pair_value_is_proven(false), pair_value(0), real_remaining_time_msec(0),
          initial_n_empties(TIME_MANAGEMENT_INITIAL_N_EMPTIES) {}
};

#if EGAROUCID_GGS3_E45_STEP98_ENABLED
constexpr const char *ai_tl_ggs3_e45_step98_reason(bool own_main, int n_empties,
        uint64_t clock_msec, std::chrono::steady_clock::time_point main_start,
        std::chrono::steady_clock::time_point completed93_at) {
    if (!own_main) return "skip-not-main";
    if (n_empties != 45) return "skip-empties";
    if (clock_msec < 100000ULL) return "skip-clock";
    if (completed93_at > main_start + std::chrono::seconds(1)) return "skip-slow93";
    return "eligible";
}

constexpr bool ai_tl_ggs3_e45_step98_can_start(bool own_main, int n_empties,
        uint64_t clock_msec, std::chrono::steady_clock::time_point main_start,
        std::chrono::steady_clock::time_point completed93_at) {
    return own_main && n_empties == 45 && clock_msec >= 100000ULL &&
        completed93_at <= main_start + std::chrono::seconds(1);
}

inline std::chrono::steady_clock::time_point ai_tl_ggs3_e45_step98_deadline(
        std::chrono::steady_clock::time_point completed93_at,
        std::chrono::steady_clock::time_point main_start, uint64_t active_time_limit) {
    return std::min(completed93_at + std::chrono::milliseconds(2000),
        main_start + std::chrono::milliseconds(active_time_limit));
}

struct AI_TL_GGS3_E45_Step98 {
    bool observed93 = false;
    bool active = false;
    bool started = false;
    uint64_t completed93_msec = 0;
    const char *status = "skip-93-incomplete";
    Search_result saved93;
    std::pair<int, int> candidate98{SCORE_UNDEFINED, MOVE_UNDEFINED};
    std::chrono::steady_clock::time_point deadline{};

    uint64_t remaining(std::chrono::steady_clock::time_point now) const {
        if (now >= deadline) return 0ULL;
        return static_cast<uint64_t>(std::chrono::ceil<std::chrono::milliseconds>(deadline - now).count());
    }

    void restore(Search_result *result) const {
        const uint64_t nodes = result->nodes, elapsed = result->time;
        *result = saved93;
        result->nodes = nodes;
        result->time = elapsed;
        result->nps = calc_nps(nodes, elapsed);
    }
};
#endif

struct AI_TL_Iteration_Diagnostics {
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
    bool enable_e45_step98 = false;
    uint64_t e45_clock_msec = 0;
#endif
#if EGAROUCID_GGS3_S34_EXACT_CAP_ENABLED
    bool enable_s34_exact_cap = false;
#endif
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
    Time_management_ggs3_verify_rescue verify_rescue;
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    Time_management_ggs3_low_clock low_clock;
#endif
    bool enable_match_revalidation;
    bool enable_pair_outcome_nws;
    int pair_value;
    int recent_policies[4];
    int recent_policy_count;
    bool reserve_held;
    bool policy_oscillation;
    bool next_selectivity_incomplete;
    uint64_t reserved_time_msec;
    int attempted_depth;
    double attempted_probability;
#if IS_GGS_TOURNAMENT
    // B4. Remember a timeout for this pair only, not a completed fail-low.
    int timed_out_pair_target = SCORE_UNDEFINED;
    bool skip_pair_retry() const {
        return enable_pair_outcome_nws && (timed_out_pair_target == 1 - pair_value ||
            timed_out_pair_target == -pair_value);
    }
    bool early_pair_exact_attempted;
    uint64_t early_pair_exact_budget;
    int early_pair_exact_proved_outcome;
#endif

    AI_TL_Iteration_Diagnostics()
        : enable_match_revalidation(false),
          enable_pair_outcome_nws(false),
          pair_value(0),
          recent_policies{MOVE_UNDEFINED, MOVE_UNDEFINED, MOVE_UNDEFINED, MOVE_UNDEFINED},
          recent_policy_count(0),
          reserve_held(false),
          policy_oscillation(false),
          next_selectivity_incomplete(false),
          reserved_time_msec(0),
          attempted_depth(-1),
          attempted_probability(0)
#if IS_GGS_TOURNAMENT
          , early_pair_exact_attempted(false),
          early_pair_exact_budget(0),
          early_pair_exact_proved_outcome(AI_TL_GGS_EARLY_PAIR_PROVED_NONE)
#endif
          {}
};

// Every phase receives the remaining portion of the same absolute deadline.
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
inline const Time_management_ggs3_low_clock *ai_tl_ggs3_clock(const AI_TL_Iteration_Diagnostics *diagnostics) {
    return diagnostics != nullptr ? &diagnostics->low_clock : nullptr;
}

inline uint64_t ai_tl_ggs3_low_clock_limit(uint64_t requested_msec, const AI_TL_Iteration_Diagnostics *diagnostics) {
    return diagnostics != nullptr ? diagnostics->low_clock.limit(requested_msec, tim()) : requested_msec;
}
#endif

#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
inline void ai_tl_ggs3_keep_book_first_result(Search_result *retry, const Search_result &first,
        const Time_management_ggs3_low_clock *clock, int n_empties, int first_beta) {
    if (clock == nullptr || !clock->active || retry->depth != 0) return;
    const uint64_t time = retry->time, nodes = retry->nodes;
    const uint64_t clog_time = retry->clog_time, clog_nodes = retry->clog_nodes;
    *retry = first;
    // A completed null-window endgame fail-high proves only a lower bound.
    if (first.is_end_search && first.probability == 100 && first.depth >= n_empties &&
        first.value != SCORE_UNDEFINED && first.value >= first_beta) {
        retry->is_exact_lower_bound = true;
    }
    retry->time = time;
    retry->nodes = nodes;
    retry->clog_time = clog_time;
    retry->clog_nodes = clog_nodes;
}
#endif

#if EGAROUCID_SKIP_SINGLE_AND_PASS
// For move selection only. Restricted move sets and value searches (including
// descendants of a choice) must still prove their scores.
inline bool ai_forced_move(Board board, Search_result *result) {
    uint64_t legal = board.get_legal();
    if (legal & (legal - 1)) return false;
    *result = Search_result();
    result->depth = 0;
    result->value = 0;
    result->policy = MOVE_PASS;
    if (legal) {
        result->policy = first_bit(&legal);
        // Match the static, unproved GGS fallback convention.
        result->value = mid_evaluate(&board);
    } else if (board.is_end()) {
        result->value = board.score_player();
        result->is_end_search = true;
        result->probability = 100;
        result->level = MAX_LEVEL;
    }
    return true;
}
#endif

inline bool ai_search_result_has_exact_value(int n_discs, const Search_result &result) {
    return
        result.is_end_search &&
        !result.is_exact_lower_bound &&
        result.probability == 100 &&
        result.depth >= HW2 - n_discs &&
        result.value != SCORE_UNDEFINED &&
        (is_valid_policy(result.policy) || result.policy == MOVE_PASS);
}

inline bool ai_search_result_has_proven_lower_bound(int n_discs, const Search_result &result) {
    return
        result.is_end_search &&
        result.probability == 100 &&
        result.depth >= HW2 - n_discs &&
        result.value != SCORE_UNDEFINED &&
        (is_valid_policy(result.policy) || result.policy == MOVE_PASS);
}

#if IS_GGS_TOURNAMENT
inline int ai_tl_ggs_pair_win_target(int proven_pair_value) {
    // A positive sum, rather than a draw, is the only successful match result.
    return 1 - proven_pair_value;
}

inline int ai_tl_ggs_pair_draw_target(int proven_pair_value) {
    return -proven_pair_value;
}

inline bool ai_tl_ggs_pair_outcome_nws_gate(const Board &board, const AI_Time_Limit_Match_Context *context) {
    return
        context != nullptr &&
        context->has_pair_result &&
        context->pair_value_is_proven &&
        ai_endgame_mpc_level_allowed(HW2 - board.n_discs(), MPC_100_LEVEL) &&
        HW2 - board.n_discs() >= AI_TL_GGS_PAIR_OUTCOME_NWS_MIN_N_EMPTY &&
        -SCORE_MAX <= ai_tl_ggs_pair_draw_target(context->pair_value) &&
        ai_tl_ggs_pair_draw_target(context->pair_value) <= SCORE_MAX;
}

struct AI_TL_GGS_Pair_Outcome_Proof {
    bool timed_out = false;
    bool complete;
    bool proved;
    int target;
    int value;
    int policy;
    uint64_t nodes;
    uint64_t elapsed;

    AI_TL_GGS_Pair_Outcome_Proof()
        : complete(false), proved(false), target(SCORE_UNDEFINED),
          value(SCORE_UNDEFINED), policy(MOVE_UNDEFINED), nodes(0), elapsed(0) {}
};

inline AI_TL_GGS_Pair_Outcome_Proof ai_tl_ggs_pair_target_nws(
    const Board &board,
    int target,
    uint64_t budget,
    bool use_multi_thread,
    thread_id_t thread_id,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    bool *searching, const Time_management_ggs3_low_clock *low_clock = nullptr
#else
    bool *searching
#endif
);

inline bool ai_tl_ggs_should_replace_complete_search_with_pair_outcome_nws(
    bool main_is_complete_search,
    const AI_TL_Iteration_Diagnostics *diagnostics,
    const Search_result &previous_result
) {
    return
        main_is_complete_search &&
        diagnostics != nullptr &&
        diagnostics->enable_pair_outcome_nws &&
        previous_result.is_end_search &&
        previous_result.probability < 100 &&
        is_valid_policy(previous_result.policy);
}

struct AI_TL_GGS_Early_Pair_Exact_Decision {
    bool start;
    bool confidence_ready;
    bool next_iteration_at_risk;
    uint64_t probe_budget;
    uint64_t fallback_reserve;
    uint64_t predicted_next_iteration_time;

    AI_TL_GGS_Early_Pair_Exact_Decision()
        : start(false), confidence_ready(false), next_iteration_at_risk(false),
          probe_budget(0), fallback_reserve(0), predicted_next_iteration_time(0) {}
};

inline AI_TL_GGS_Early_Pair_Exact_Decision ai_tl_ggs_early_pair_exact_decision(
    bool already_attempted,
    bool main_is_end_search,
    bool main_is_complete_search,
    const AI_TL_Iteration_Diagnostics *diagnostics,
    const Search_result &previous_result,
    uint64_t remaining_time,
    uint64_t previous_iteration_time
) {
    AI_TL_GGS_Early_Pair_Exact_Decision decision;
    if (
        !AI_TL_GGS_EARLY_PAIR_EXACT_NWS_ENABLED ||
        already_attempted ||
        !main_is_end_search ||
        main_is_complete_search ||
        diagnostics == nullptr ||
        !diagnostics->enable_pair_outcome_nws ||
        !previous_result.is_end_search ||
        previous_result.probability >= 100 ||
        !is_valid_policy(previous_result.policy) ||
        remaining_time < AI_TL_GGS_EARLY_PAIR_EXACT_MIN_REMAINING_TIME ||
        previous_iteration_time == 0ULL
    ) {
        return decision;
    }

    decision.predicted_next_iteration_time = previous_iteration_time > UINT64_MAX / 2ULL ?
        UINT64_MAX : previous_iteration_time * 2ULL;
    const uint64_t desired_fallback = previous_iteration_time >
            (UINT64_MAX - AI_TL_GGS_EARLY_PAIR_EXACT_FALLBACK_OVERHEAD) / 2ULL ?
        UINT64_MAX :
        previous_iteration_time * 2ULL + AI_TL_GGS_EARLY_PAIR_EXACT_FALLBACK_OVERHEAD;
    decision.fallback_reserve = std::max<uint64_t>(
        AI_TL_GGS_EARLY_PAIR_EXACT_MIN_FALLBACK_RESERVE,
        desired_fallback
    );
    decision.fallback_reserve = std::min<uint64_t>(
        decision.fallback_reserve,
        remaining_time - AI_TL_GGS_EARLY_PAIR_EXACT_MIN_BUDGET
    );

    const uint64_t fraction_budget =
        remaining_time * AI_TL_GGS_EARLY_PAIR_EXACT_BUDGET_PERCENT / 100ULL;
    decision.probe_budget = std::min<uint64_t>(
        fraction_budget,
        remaining_time - decision.fallback_reserve
    );
    if (decision.probe_budget < AI_TL_GGS_EARLY_PAIR_EXACT_MIN_BUDGET) {
        decision.probe_budget = 0ULL;
        return decision;
    }

    decision.confidence_ready =
        previous_result.probability >= AI_TL_GGS_EARLY_PAIR_EXACT_MIN_PREVIOUS_PROBABILITY;
    decision.next_iteration_at_risk =
        decision.predicted_next_iteration_time >= remaining_time - decision.fallback_reserve;
    decision.start = decision.confidence_ready || decision.next_iteration_at_risk;
    return decision;
}

inline int ai_tl_ggs_match_outcome(int value) {
    return (value > 0) - (value < 0);
}

inline bool ai_tl_ggs_crosses_match_boundary(int pair_value, int current_value, int alternative_value) {
    return ai_tl_ggs_match_outcome(pair_value + current_value) !=
           ai_tl_ggs_match_outcome(pair_value + alternative_value);
}

inline bool ai_tl_ggs_match_revalidation_should_switch(
    int pair_value,
    int current_value,
    int alternative_value
) {
    return
        alternative_value >= current_value + AI_TL_GGS_MATCH_REVALIDATE_SWITCH_MARGIN &&
        ai_tl_ggs_crosses_match_boundary(pair_value, current_value, alternative_value);
}

inline bool ai_tl_ggs_match_boundary_precheck(int pair_value, int current_value) {
    return std::abs(pair_value + current_value) <= AI_TL_GGS_MATCH_REVALIDATE_BOUNDARY_PRECHECK_MARGIN;
}

inline bool ai_tl_ggs_match_revalidation_gate(
    const Board &board,
    uint64_t time_limit,
    const AI_Time_Limit_Match_Context *context
) {
    const int n_empties = HW2 - board.n_discs();
    return
        context != nullptr &&
        context->has_pair_result &&
        AI_TL_GGS_MATCH_REVALIDATE_MIN_N_EMPTY <= n_empties &&
        n_empties <= AI_TL_GGS_MATCH_REVALIDATE_MAX_N_EMPTY &&
        context->real_remaining_time_msec >= AI_TL_GGS_MATCH_REVALIDATE_MIN_REMAINING_TIME &&
        AI_TL_GGS_MATCH_REVALIDATE_MIN_TIME_LIMIT <= time_limit &&
        time_limit <= AI_TL_GGS_MATCH_REVALIDATE_MAX_TIME_LIMIT;
}

inline void ai_tl_record_recent_policy(AI_TL_Iteration_Diagnostics *diagnostics, int policy) {
    if (diagnostics == nullptr || !is_valid_policy(policy)) {
        return;
    }
    if (diagnostics->recent_policy_count < AI_TL_GGS_MATCH_REVALIDATE_RECENT_ITERATIONS) {
        diagnostics->recent_policies[diagnostics->recent_policy_count++] = policy;
        return;
    }
    for (int i = 1; i < AI_TL_GGS_MATCH_REVALIDATE_RECENT_ITERATIONS; ++i) {
        diagnostics->recent_policies[i - 1] = diagnostics->recent_policies[i];
    }
    diagnostics->recent_policies[AI_TL_GGS_MATCH_REVALIDATE_RECENT_ITERATIONS - 1] = policy;
}

inline int ai_tl_recent_policy_changes(const AI_TL_Iteration_Diagnostics *diagnostics) {
    if (diagnostics == nullptr) {
        return 0;
    }
    int changes = 0;
    for (int i = 1; i < diagnostics->recent_policy_count; ++i) {
        changes += diagnostics->recent_policies[i - 1] != diagnostics->recent_policies[i];
    }
    return changes;
}

inline bool ai_tl_ggs_should_hold_match_reserve(
    AI_TL_Iteration_Diagnostics *diagnostics,
    const Search_result &result,
    int attempted_depth,
    double attempted_probability
) {
    if (
        diagnostics == nullptr ||
        !diagnostics->enable_match_revalidation ||
        !is_valid_policy(result.policy) ||
        result.value == SCORE_UNDEFINED
    ) {
        return false;
    }
    diagnostics->attempted_depth = attempted_depth;
    diagnostics->attempted_probability = attempted_probability;
    diagnostics->policy_oscillation =
        ai_tl_recent_policy_changes(diagnostics) >= AI_TL_GGS_MATCH_REVALIDATE_MIN_POLICY_CHANGES;
    diagnostics->next_selectivity_incomplete =
        attempted_depth == result.depth && attempted_probability > result.probability;
    return
        (diagnostics->policy_oscillation || diagnostics->next_selectivity_incomplete) &&
        ai_tl_ggs_match_boundary_precheck(diagnostics->pair_value, result.value);
}
#endif

struct Ponder_elem {
    Flip flip;
    double value;
    int count;
    int level;
    int depth;
    uint_fast8_t mpc_level;
    int selfplay_count;
    bool is_endgame_search;
    bool is_complete_search;
    std::string response_board_key;
    Search_result response;
};

std::vector<Ponder_elem> ai_ponder(Board board, bool show_log, thread_id_t thread_id, bool *searching);
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
std::vector<Ponder_elem> ai_get_values(Board board, bool show_log, uint64_t time_limit, thread_id_t thread_id, const Time_management_ggs3_low_clock *low_clock = nullptr);
#else
std::vector<Ponder_elem> ai_get_values(Board board, bool show_log, uint64_t time_limit, thread_id_t thread_id);
#endif
std::pair<int, int> ponder_selfplay(Board board_start, int root_depth, uint_fast8_t root_mpc_level, bool show_log, bool use_multi_thread, bool *searching);
std::vector<Ponder_elem> ai_align_move_levels(Board board, bool show_log, std::vector<Ponder_elem> move_list, int n_good_moves, uint64_t time_limit, thread_id_t thread_id, int aligned_min_level);
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
std::vector<Ponder_elem> ai_additional_selfplay(Board board, bool show_log, std::vector<Ponder_elem> move_list, int n_good_moves, double threshold, uint64_t time_limit, thread_id_t thread_id, int initial_level = 21, uint64_t *elapsed_out = nullptr, bool *early_confident_out = nullptr, const Time_management_ggs3_low_clock *low_clock = nullptr);
#else
std::vector<Ponder_elem> ai_additional_selfplay(Board board, bool show_log, std::vector<Ponder_elem> move_list, int n_good_moves, double threshold, uint64_t time_limit, thread_id_t thread_id, int initial_level = 21, uint64_t *elapsed_out = nullptr, bool *early_confident_out = nullptr);
#endif
Search_result ai_legal_window(Board board, int alpha, int beta, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, uint64_t use_legal);
Search_result selfplay_and_analyze_search_result(Board board, int level, bool show_log, thread_id_t thread_id, bool *searching);

inline uint64_t get_this_search_time_limit(uint64_t time_limit, uint64_t elapsed) {
    if (time_limit <= elapsed) {
        return 0;
    }
    return time_limit - elapsed;
}

inline int get_ai_tl_mid_verify_mpc_level(int depth) {
    if (depth < AI_TL_MID_VERIFY_MIN_DEPTH) {
        return MPC_74_LEVEL;
    }
#if IS_GGS_TOURNAMENT
    return depth >= AI_TL_GGS_MID_VERIFY_93_MIN_DEPTH ? MPC_93_LEVEL : MPC_88_LEVEL;
#else
    return depth >= 31 ? MPC_93_LEVEL : MPC_88_LEVEL;
#endif
}

inline int get_ai_tl_early_break_mpc_level(int depth) {
    if (depth < AI_TL_EARLY_BREAK_VERIFY_MIN_DEPTH) {
        return MPC_74_LEVEL;
    }
    return MPC_88_LEVEL;
}

inline uint_fast8_t get_ai_tl_policy_change_verify_mpc_level(int depth, uint_fast8_t mpc_level) {
    if (depth < AI_TL_POLICY_CHANGE_VERIFY_MIN_DEPTH) {
        return mpc_level;
    }
    return std::max<uint_fast8_t>(mpc_level, AI_TL_POLICY_CHANGE_VERIFY_MPC_LEVEL);
}

struct AI_TL_Early_Endgame_Decision {
    bool start;
    const char *reason;
    double node_growth;
    uint64_t predicted_next_mid_msec;
    uint64_t endgame_reserve_msec;

    AI_TL_Early_Endgame_Decision()
        : start(false),
          reason("none"),
          node_growth(1.0),
          predicted_next_mid_msec(0ULL),
          endgame_reserve_msec(0ULL) {}
};

#if EGAROUCID_GGS3_ROOT_WINNER_RECHECK_ENABLED
inline double ai_tl_next_iteration_growth(uint64_t nodes, uint64_t previous_nodes,
                                          uint64_t msec, uint64_t previous_msec) {
    double growth = 1.0;
    if (previous_nodes > 0ULL) {
        growth = (double)nodes / (double)previous_nodes;
    } else if (previous_msec > 0ULL) {
        growth = (double)msec / (double)previous_msec;
    }
    return std::clamp(growth, 1.25, 3.0);
}
#endif

inline AI_TL_Early_Endgame_Decision ai_tl_early_endgame_decision(
    int n_empties,
    int depth,
    uint_fast8_t mpc_level,
    bool is_end_search,
    bool search_success,
    uint64_t elapsed_msec,
    uint64_t time_limit_msec,
    uint64_t iteration_msec,
    uint64_t iteration_nodes,
    uint64_t previous_iteration_msec,
    uint64_t previous_iteration_nodes
) {
    AI_TL_Early_Endgame_Decision decision;
#if !EGAROUCID_EARLY_ENDGAME_SCHEDULE
    (void)n_empties;
    (void)depth;
    (void)mpc_level;
    (void)is_end_search;
    (void)search_success;
    (void)elapsed_msec;
    (void)time_limit_msec;
    (void)iteration_msec;
    (void)iteration_nodes;
    (void)previous_iteration_msec;
    (void)previous_iteration_nodes;
    return decision;
#else
    if (
        is_end_search ||
        !search_success ||
        n_empties < AI_TL_EARLY_ENDGAME_MIN_N_EMPTY ||
        AI_TL_EARLY_ENDGAME_MAX_N_EMPTY < n_empties
    ) {
        return decision;
    }

    if (depth >= AI_TL_EARLY_ENDGAME_FIXED_DEPTH && mpc_level >= MPC_93_LEVEL) {
        decision.start = true;
        decision.reason = "fixed-30@93";
        return decision;
    }

    if (depth >= AI_TL_EARLY_ENDGAME_FIXED_DEPTH - 1 && mpc_level >= MPC_88_LEVEL) {
        decision.start = true;
        decision.reason = "fixed-29@88";
        return decision;
    }

    const bool confidence_ready =
        (depth >= AI_TL_EARLY_ENDGAME_FIXED_DEPTH - 1 && mpc_level >= MPC_74_LEVEL) ||
        (depth >= AI_TL_EARLY_ENDGAME_FIXED_DEPTH - 2 && mpc_level >= MPC_88_LEVEL);
    if (!confidence_ready || elapsed_msec >= time_limit_msec) {
        return decision;
    }

#if EGAROUCID_GGS3_ROOT_WINNER_RECHECK_ENABLED
    decision.node_growth = ai_tl_next_iteration_growth(iteration_nodes, previous_iteration_nodes,
                                                       iteration_msec, previous_iteration_msec);
#else
    if (previous_iteration_nodes > 0ULL) {
        decision.node_growth = (double)iteration_nodes / (double)previous_iteration_nodes;
    } else if (previous_iteration_msec > 0ULL) {
        decision.node_growth = (double)iteration_msec / (double)previous_iteration_msec;
    }
    decision.node_growth = std::max(1.25, std::min(3.0, decision.node_growth));
#endif
    decision.predicted_next_mid_msec = std::max<uint64_t>(
        iteration_msec,
        (uint64_t)std::ceil((double)iteration_msec * decision.node_growth)
    );
    decision.endgame_reserve_msec = std::max<uint64_t>(
        AI_TL_EARLY_ENDGAME_MIN_RESERVE_MSEC,
        time_limit_msec * AI_TL_EARLY_ENDGAME_RESERVE_PERCENT / 100ULL
    );
    const uint64_t remaining_msec = time_limit_msec - elapsed_msec;
    decision.start = remaining_msec <=
        decision.endgame_reserve_msec + decision.predicted_next_mid_msec;
    decision.reason = decision.start ? "dynamic-budget" : "none";
    return decision;
#endif
}

#if IS_GGS_TOURNAMENT
inline bool ai_tl_ggs_should_keep_high_confidence_previous(
    int max_depth,
    int main_depth,
    uint_fast8_t main_mpc_level,
    bool main_is_complete_search,
    bool main_is_end_search,
    const Search_result &previous_result,
    int current_value,
    int current_policy,
    uint64_t legal
) {
    return
        !main_is_complete_search &&
        !main_is_end_search &&
        AI_TL_GGS_HIGH_CONF_STICK_MIN_N_EMPTY <= max_depth &&
        max_depth <= AI_TL_GGS_HIGH_CONF_STICK_MAX_N_EMPTY &&
        main_depth >= AI_TL_GGS_HIGH_CONF_STICK_MIN_DEPTH &&
        main_mpc_level == MPC_74_LEVEL &&
        previous_result.probability >= AI_TL_GGS_HIGH_CONF_STICK_MIN_PREV_PROBABILITY &&
        previous_result.depth + 1 >= main_depth &&
        is_valid_policy(previous_result.policy) &&
        is_valid_policy(current_policy) &&
        previous_result.policy != current_policy &&
        (legal & (1ULL << previous_result.policy)) &&
        (legal & (1ULL << current_policy)) &&
        previous_result.value != SCORE_UNDEFINED &&
        current_value <= previous_result.value + AI_TL_GGS_HIGH_CONF_STICK_MAX_GAIN;
}

inline bool ai_tl_ggs_should_use_main_on_verify_timeout(
    bool main_is_end_search,
    bool previous_is_end_search,
    double main_probability,
    double previous_probability,
    bool new_full_complete,
    bool previous_nws_complete,
    int previous_nws_value,
    int new_full_value
) {
    if (!main_is_end_search) {
        return false;
    }
    if (new_full_complete) {
        // A completed full-window search of the new move is sufficient unless
        // the previous move has already failed high against that exact value.
        return !previous_nws_complete || previous_nws_value <= new_full_value;
    }
    // The root search itself searched every legal move.  Prefer it when it is
    // the first endgame iteration, or when it raises endgame selectivity.
    return !previous_is_end_search || main_probability > previous_probability;
}

inline bool ai_tl_ggs_can_keep_previous_on_verify_timeout(
    uint64_t time_limit,
    double previous_probability,
    int previous_depth,
    int main_depth
) {
    return
        time_limit < AI_TL_GGS_VERIFY_TIMEOUT_LOW_CONF_KEEP_MAX_TIME ||
        (
            previous_probability >= AI_TL_GGS_VERIFY_TIMEOUT_KEEP_MIN_PROBABILITY &&
            previous_depth + 1 >= main_depth
        );
}
#endif

#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
struct AI_TL_GGS3_Verify_Timeout_Decision {
    bool use_main_end;
    bool keep_old;
    bool keep_old_mpc_step;
};

// Shared by the rescue gate and final timeout fallback so they cannot disagree.
inline AI_TL_GGS3_Verify_Timeout_Decision ai_tl_ggs3_verify_timeout_decision(
        uint64_t time_limit, int n_empties, int main_depth, uint_fast8_t main_mpc_level,
        bool main_is_end_search, const Search_result &previous, int main_value, uint64_t legal,
        bool new_complete, int new_value, bool previous_nws_complete, int previous_nws_value,
        int mid93_depth = -1, int mid93_policy = MOVE_UNDEFINED) {
    const bool use_main_end = ai_tl_ggs_should_use_main_on_verify_timeout(
        main_is_end_search, previous.is_end_search, SELECTIVITY_PERCENTAGE[main_mpc_level],
        previous.probability, new_complete, previous_nws_complete, previous_nws_value, new_value);
    const bool can_keep = !use_main_end && ai_tl_ggs_can_keep_previous_on_verify_timeout(
        time_limit, previous.probability, previous.depth, main_depth);
    bool keep_old_mpc_step = false;
#if defined(EGAROUCID_GGS3_KEEP_OLD_MPC_STEP) && EGAROUCID_GGS3_KEEP_OLD_MPC_STEP
    keep_old_mpc_step = !can_keep && !main_is_end_search && !previous.is_end_search &&
        n_empties >= EGAROUCID_GGS3_KEEP_OLD_MIN_N_EMPTY &&
        n_empties <= EGAROUCID_GGS3_KEEP_OLD_MAX_N_EMPTY &&
        previous.depth == main_depth && previous.probability == SELECTIVITY_PERCENTAGE[MPC_74_LEVEL] &&
        main_mpc_level == MPC_88_LEVEL && !new_complete && main_value <= previous.value &&
        mid93_depth == main_depth - 1 && mid93_policy == previous.policy;
#endif
    const bool keep_old = (can_keep || keep_old_mpc_step) && is_valid_policy(previous.policy) &&
        (legal & (1ULL << previous.policy)) && previous.value != SCORE_UNDEFINED &&
        main_value <= previous.value + AI_TL_VERIFY_TIMEOUT_KEEP_MARGIN;
    return {use_main_end, keep_old, keep_old_mpc_step};
}
#endif

struct Lazy_smp_worker_result {
    Search_result result;
    int worker_idx;
    uint64_t nodes;
    bool completed_target;

    Lazy_smp_worker_result()
        : worker_idx(0), nodes(0), completed_target(false) {}
};

constexpr int LAZY_SMP_MIN_MID_DEPTH = 23;
constexpr int LAZY_SMP_MIN_END_DEPTH = 30;
#if IS_GGS_TOURNAMENT
    #ifndef GGS_TOURNAMENT_USE_MID_ROOT_LAZY_SMP
        #define GGS_TOURNAMENT_USE_MID_ROOT_LAZY_SMP true
    #endif
#else
    #define GGS_TOURNAMENT_USE_MID_ROOT_LAZY_SMP false
#endif
constexpr bool USE_MID_ROOT_LAZY_SMP = GGS_TOURNAMENT_USE_MID_ROOT_LAZY_SMP;
constexpr int LAZY_SMP_MAX_MID_HELPER_THREADS = THREAD_SIZE_DEFAULT;
constexpr int LAZY_SMP_MAX_END_HELPER_THREADS = 2;
constexpr int LAZY_SMP_END_HELPER_MAX_ROOT_MOVES = 8;
#if IS_GGS_TOURNAMENT
    #ifndef GGS_TOURNAMENT_LAZY_SMP_MIN_PURE_MID_THREADS
        #define GGS_TOURNAMENT_LAZY_SMP_MIN_PURE_MID_THREADS 5
    #endif
    #ifndef GGS_TOURNAMENT_LAZY_SMP_MAX_PURE_MID_DEPTH
        #define GGS_TOURNAMENT_LAZY_SMP_MAX_PURE_MID_DEPTH 32
    #endif
#else
    #define GGS_TOURNAMENT_LAZY_SMP_MIN_PURE_MID_THREADS 12
    #define GGS_TOURNAMENT_LAZY_SMP_MAX_PURE_MID_DEPTH 23
#endif
constexpr int LAZY_SMP_MIN_PURE_MID_THREADS = GGS_TOURNAMENT_LAZY_SMP_MIN_PURE_MID_THREADS;
constexpr int LAZY_SMP_MAX_PURE_MID_DEPTH = GGS_TOURNAMENT_LAZY_SMP_MAX_PURE_MID_DEPTH;

inline int lazy_smp_depth_bias(int worker_idx) {
    if (worker_idx <= 0) {
        return 0;
    }
    return std::min(3, ctz_uint32((uint32_t)worker_idx) + 1);
}

inline uint_fast8_t lazy_smp_worker_mpc(uint_fast8_t mpc_level, int worker_idx, bool is_end_search, bool is_target_search) {
    if (is_end_search || is_target_search || worker_idx <= 0) {
        return mpc_level;
    }
    if ((worker_idx & 3) == 0 && mpc_level < MPC_100_LEVEL) {
        return mpc_level + 1;
    }
    return mpc_level;
}

inline bool lazy_smp_has_target_result(const Lazy_smp_worker_result &worker_result) {
    return worker_result.completed_target && worker_result.result.value != SCORE_UNDEFINED && 0 <= worker_result.result.policy && worker_result.result.policy <= MOVE_PASS;
}

inline int get_root_wipeout_move(Board *board, uint64_t legal) {
    if (legal == 0ULL) {
        return MOVE_UNDEFINED;
    }
    Flip flip;
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        calc_flip(&flip, board, cell);
        if (flip.flip == board->opponent) {
            return (int)cell;
        }
    }
    return MOVE_UNDEFINED;
}

inline Search_result lazy_smp_select_result(const std::vector<Lazy_smp_worker_result> &worker_results, const Search_result &fallback_result) {
    int min_value = SCORE_INF;
    bool has_target = false;
    for (const Lazy_smp_worker_result &worker_result: worker_results) {
        if (lazy_smp_has_target_result(worker_result)) {
            min_value = std::min(min_value, worker_result.result.value);
            has_target = true;
        }
    }
    if (!has_target) {
        return fallback_result;
    }

    int64_t policy_votes[MOVE_PASS + 1] = {};
    for (const Lazy_smp_worker_result &worker_result: worker_results) {
        if (!lazy_smp_has_target_result(worker_result)) {
            continue;
        }
        const Search_result &candidate = worker_result.result;
        policy_votes[candidate.policy] += (int64_t)(candidate.value - min_value + HW2 + 1) * std::max(1, candidate.depth);
    }

    const Lazy_smp_worker_result *best_worker = nullptr;
    for (const Lazy_smp_worker_result &worker_result: worker_results) {
        if (!lazy_smp_has_target_result(worker_result)) {
            continue;
        }
        if (best_worker == nullptr) {
            best_worker = &worker_result;
            continue;
        }
        const Search_result &candidate = worker_result.result;
        const Search_result &best = best_worker->result;
        const int64_t candidate_votes = policy_votes[candidate.policy];
        const int64_t best_votes = policy_votes[best.policy];
        if (
            candidate_votes > best_votes ||
            (candidate_votes == best_votes && candidate.depth > best.depth) ||
            (candidate_votes == best_votes && candidate.depth == best.depth && candidate.probability > best.probability) ||
            (candidate_votes == best_votes && candidate.depth == best.depth && candidate.probability == best.probability && candidate.value > best.value)
        ) {
            best_worker = &worker_result;
        }
    }
    return best_worker == nullptr ? fallback_result : best_worker->result;
}

inline void lazy_smp_advance_depth(int *main_depth, int *main_mpc_level, int depth, uint_fast8_t target_mpc_level, bool is_end_search) {
    if (is_end_search && *main_depth >= depth - IDSEARCH_ENDSEARCH_PRESEARCH_OFFSET) {
        if (*main_depth < depth) {
            *main_depth = depth;
            if (depth <= 27 && target_mpc_level >= MPC_88_LEVEL) {
                *main_mpc_level = MPC_88_LEVEL;
            } else {
                *main_mpc_level = MPC_74_LEVEL;
            }
        } else {
            if (*main_mpc_level < target_mpc_level) {
                if (
                    (*main_mpc_level >= MPC_74_LEVEL && target_mpc_level > MPC_74_LEVEL && depth <= 22) ||
                    (*main_mpc_level >= MPC_88_LEVEL && target_mpc_level > MPC_88_LEVEL && depth <= 25) ||
                    (*main_mpc_level >= MPC_93_LEVEL && target_mpc_level > MPC_93_LEVEL && depth <= 29) ||
                    (*main_mpc_level >= MPC_98_LEVEL && target_mpc_level > MPC_98_LEVEL)
                ) {
#if EGAROUCID_EXACT100_ASPIRATION
                    // Fixed-level ID normally jumps from 74..98% straight to
                    // exact. Charge the extra 99.9% iteration to this search.
                    if (target_mpc_level == MPC_100_LEVEL && *main_mpc_level < MPC_999_LEVEL)
                        *main_mpc_level = MPC_999_LEVEL;
                    else
#endif
                    *main_mpc_level = target_mpc_level;
                } else {
                    ++(*main_mpc_level);
                }
            } else {
                *main_depth = depth + 1;
            }
        }
    } else {
        if (*main_depth <= 15 && *main_depth < depth - 3) {
            *main_depth += 3;
        } else {
            ++(*main_depth);
        }
    }
}

#if EGAROUCID_EXACT100_ASPIRATION
struct Root_prediction {
    int value = SCORE_UNDEFINED;
    bool high_confidence_end = false;
    void record(int raw, int move, bool end, int mpc) {
        value = raw;
        high_confidence_end = end && (mpc == MPC_999_LEVEL || mpc == MPC_9999_LEVEL) &&
            is_valid_policy(move) && raw >= -SCORE_MAX && raw <= SCORE_MAX;
    }
};
#else
using Root_prediction = int;
#endif

// EGAROUCID_ROOT_ASPIRATION = d (setting.hpp): search the root in [predicted - d, predicted + d] (inside
// [alpha, beta]). first_nega_scout_legal is fail-soft: a fail low returning r means "root value <= r", a
// fail high returning r means "root value >= r". After a fail low the root is searched again in
// [alpha, r] (after a fail high in [r, beta]); if that search fails high (low) returning exactly r, the
// two bounds meet and r is the root value. Any other result outside the window contradicts the first
// search (search instability with MPC), and the original window is searched. At most 3 root searches.
// With EGAROUCID_SCORE_SCALE 2 or 4 the bounds are rounded to discs, so meeting bounds prove only the rounded
// value (a worse move with the same rounded value could be returned); there the original window is searched.
// predicted = SCORE_UNDEFINED searches the original window. *researches counts the extra root searches.
inline std::pair<int, int> first_nega_scout_legal_aspiration(Search *search, int alpha, int beta, Root_prediction prediction, const int depth, const bool is_end_search, const std::vector<Clog_result> clogs, uint64_t legal, uint64_t strt, bool *searching, int *researches) {
#if EGAROUCID_EXACT100_ASPIRATION
    const int predicted = prediction.value;
    if (is_end_search && search->mpc_level == MPC_100_LEVEL && prediction.high_confidence_end &&
        alpha == -SCORE_MAX && beta == SCORE_MAX && SEARCH_SCORE_SCALE == 1) {
        // Terminal scores are even. Round an odd estimate towards zero.
        const int center = (predicted / 2) * 2;
        int radius = EGAROUCID_EXACT100_ASPIRATION;
        int a = std::max(alpha, center - radius);
        int b = std::min(beta, center + radius);
        for (;;) {
            const auto r = first_nega_scout_legal(search, a, b, depth, true, clogs, legal, strt, searching);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            if (!search_cancellation_load(searching)) return r;
#else
            if (!*searching) return r;
#endif
            if (!global_searching || r.first == SCORE_UNDEFINED ||
                ((r.first > a || a == alpha) && (r.first < b || b == beta))) return r;
            // Keep the last bound strictly INSIDE the next window. A fail-low
            // does not establish an optimal move, even if the score is tight.
            ++*researches;
#if EGAROUCID_EXACT100_STEP
            if (radius < 8) {
                radius = std::max(4, 2 * radius);
                if (r.first <= a) a = std::max(alpha, std::min(center - radius, r.first - 1));
                else b = std::min(beta, std::max(center + radius, r.first + 1));
                continue;
            }
#endif
            // Retry with the original window, using the same TT and deadline.
            a = alpha;
            b = beta;
        }
    }
#else
    const int predicted = prediction;
#endif
#if EGAROUCID_ROOT_ASPIRATION
    if (predicted != SCORE_UNDEFINED && alpha < beta) {
        int a = std::max(alpha, predicted - EGAROUCID_ROOT_ASPIRATION);
        int b = std::min(beta, predicted + EGAROUCID_ROOT_ASPIRATION);
        if (a >= b) {
            a = alpha;
            b = beta;
        }
        bool upper_known = false; // b is an upper bound returned by an earlier fail low
        bool lower_known = false; // a is a lower bound returned by an earlier fail high
        int lower_move = MOVE_UNDEFINED; // the move that failed high in that search (its value is >= a)
        while (alpha < a || b < beta) {
            const std::pair<int, int> r = first_nega_scout_legal(search, a, b, depth, is_end_search, clogs, legal, strt, searching);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            if (!(search_cancellation_load(searching)) || !global_searching || r.first == SCORE_UNDEFINED || (a < r.first && r.first < b)) {
#else
            if (!(*searching) || !global_searching || r.first == SCORE_UNDEFINED || (a < r.first && r.first < b)) {
#endif
                return r;
            }
            if (r.first <= a) { // fail low: root value <= r.first
                if (lower_known) {
                    if (r.first == a && SEARCH_SCORE_SCALE == 1) {
                        // root value >= a (earlier fail high) and <= a. The move of a fail low is only the
                        // move with the largest upper bound, so the move that failed high is returned.
                        return std::make_pair(r.first, lower_move);
                    }
                    a = alpha; // contradiction: search the original window
                    b = beta;
                } else if (r.first <= alpha) {
                    return r;
                } else {
                    a = alpha;
                    b = r.first;
                    upper_known = true;
                }
            } else { // fail high: root value >= r.first
                if (upper_known) {
                    if (r.first == b && SEARCH_SCORE_SCALE == 1) {
                        return r; // root value <= b (earlier fail low) and >= b
                    }
                    a = alpha; // contradiction: search the original window
                    b = beta;
                } else if (beta <= r.first) {
                    return r;
                } else {
                    a = r.first;
                    b = beta;
                    lower_known = true;
                    lower_move = r.second;
                }
            }
            ++(*researches);
        }
    }
#else
    (void)predicted;
    (void)researches;
#endif
    return first_nega_scout_legal(search, alpha, beta, depth, is_end_search, clogs, legal, strt, searching);
}

inline Lazy_smp_worker_result lazy_smp_worker(
    Board board,
    int alpha,
    int beta,
    int depth,
    uint_fast8_t mpc_level,
    std::vector<Clog_result> clogs,
    uint64_t use_legal,
    int worker_idx,
    thread_id_t thread_id,
    uint64_t strt,
    bool *searching,
    bool show_log,
    bool use_tree_parallel,
    bool preserve_main_presearch_importance
) {
    Lazy_smp_worker_result worker_result;
    worker_result.worker_idx = worker_idx;
    Search_result *result = &worker_result.result;
    result->value = SCORE_UNDEFINED;

    int main_depth = 1;
    int main_mpc_level = mpc_level;
    const int max_depth = HW2 - board.n_discs();
    depth = std::min(depth, max_depth);
    const bool is_end_search = (depth == max_depth);
    if (is_end_search) {
        main_mpc_level = MPC_74_LEVEL;
    }
    const int depth_bias = lazy_smp_depth_bias(worker_idx);
#if EGAROUCID_EXACT100_ASPIRATION
    Root_prediction aspiration_predicted;
#else
    int aspiration_predicted = SCORE_UNDEFINED; // raw value of the previous completed iteration
#endif

#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    while (main_depth <= depth && main_mpc_level <= mpc_level && global_searching && search_cancellation_load(searching)) {
#else
    while (main_depth <= depth && main_mpc_level <= mpc_level && global_searching && *searching) {
#endif
        int worker_depth = main_depth;
        bool target_iteration = (main_depth == depth) && (main_mpc_level == mpc_level);
        if (worker_idx > 0 && target_iteration && is_end_search) {
            break;
        }
        if (worker_idx > 0 && !target_iteration) {
            worker_depth = std::min(depth, main_depth + depth_bias);
        }
        bool worker_is_end_search = false;
        if (worker_depth >= max_depth) {
            worker_is_end_search = true;
            worker_depth = max_depth;
        }
        uint_fast8_t worker_mpc_level = lazy_smp_worker_mpc((uint_fast8_t)main_mpc_level, worker_idx, worker_is_end_search, target_iteration);
        if (worker_is_end_search && !ai_endgame_mpc_level_allowed(max_depth, worker_mpc_level)) {
            break;
        }
        bool worker_is_target = (worker_depth == depth) && (worker_mpc_level == mpc_level);

        Search main_search(&board, worker_mpc_level, use_tree_parallel, !worker_is_target);
        main_search.thread_id = thread_id;
        main_search.lazy_smp_worker_idx = use_tree_parallel ? ((worker_idx == 0 && preserve_main_presearch_importance) ? -1 : worker_idx) : 0;
        int aspiration_researches = 0;
        std::pair<int, int> id_result = first_nega_scout_legal_aspiration(&main_search, alpha, beta, aspiration_predicted, worker_depth, worker_is_end_search, clogs, use_legal, strt, searching, &aspiration_researches);
        result->nodes += main_search.n_nodes;
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
        ybwc_stats_root_nodes.fetch_add(main_search.n_nodes, std::memory_order_relaxed);
        ybwc_stats_wasted_nodes.fetch_add(main_search.n_ybwc_wasted, std::memory_order_relaxed);
#endif

#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (search_cancellation_load(searching)) {
#else
        if (*searching) {
#endif
#if EGAROUCID_EXACT100_ASPIRATION
            aspiration_predicted.record(id_result.first, id_result.second, worker_is_end_search, worker_mpc_level);
#else
            aspiration_predicted = id_result.first;
#endif
            if (result->value != SCORE_UNDEFINED && !worker_is_end_search) {
                double n_value = (0.9 * result->value + 1.1 * id_result.first) / 2.0;
                result->value = round(n_value);
            } else {
                result->value = id_result.first;
            }
            result->policy = id_result.second;
            result->depth = worker_depth;
            result->is_end_search = worker_is_end_search;
            result->probability = SELECTIVITY_PERCENTAGE[worker_mpc_level];
            if (worker_is_target) {
                worker_result.completed_target = true;
            }
        }

        result->time = tim() - strt;
        result->nps = calc_nps(result->nodes, result->time);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (search_cancellation_load(searching) && global_searching && id_result.first != SCORE_UNDEFINED) {
#else
        if (*searching && global_searching && id_result.first != SCORE_UNDEFINED) {
#endif
            report_search_progress(worker_depth, SELECTIVITY_PERCENTAGE[worker_mpc_level], result->value);
        }
        if (show_log) {
            if (worker_is_target) {
                std::cerr << "main ";
            } else {
                std::cerr << "pre ";
            }
            if (worker_is_end_search) {
                std::cerr << "end ";
            } else {
                std::cerr << "mid ";
            }
            std::cerr << "depth " << result->depth << "@" << SELECTIVITY_PERCENTAGE[worker_mpc_level] << "%"
                      << " mpc_level=" << int(worker_mpc_level)
                      << " value " << result->value << " (raw " << id_result.first << ") policy " << idx_to_coord(id_result.second)
                      << " n_nodes " << result->nodes << " time " << result->time << " NPS " << result->nps
#if EGAROUCID_ROOT_ASPIRATION
                      << " asp_re " << aspiration_researches
#endif
                      << std::endl;
        }
        if (worker_result.completed_target && worker_idx > 0) {
            break;
        }
        lazy_smp_advance_depth(&main_depth, &main_mpc_level, depth, mpc_level, is_end_search);
    }
    worker_result.nodes = result->nodes;
    return worker_result;
}

void iterative_deepening_search(Board board, int alpha, int beta, int depth, uint_fast8_t mpc_level, bool show_log, std::vector<Clog_result> clogs, uint64_t use_legal, bool use_multi_thread, thread_id_t thread_id, Search_result *result, bool *searching) {
    uint64_t strt = tim();
    int max_helper_threads = thread_pool.get_max_thread_size(thread_id);
    if (max_helper_threads == THREAD_SIZE_DEFAULT) {
        max_helper_threads = thread_pool.size();
    }
    const int n_usable_threads = use_multi_thread ? std::min(thread_pool.size(), max_helper_threads) + 1 : 1;
    if (show_log) {
        std::cerr << "thread pool size " << thread_pool.size() << " n_idle " << thread_pool.get_n_idle() << std::endl;
    }

    const int max_depth = HW2 - board.n_discs();
    const bool is_end_search = depth >= max_depth;
#if USE_YBWC_SPLIT_STATISTICS
    if (is_end_search) {
        ybwc_split_stats_reset();
    }
#endif
    const uint64_t root_legal = use_legal == LEGAL_UNDEFINED ? board.get_legal() : use_legal;
    const int wipeout_move = get_root_wipeout_move(&board, root_legal);
    if (wipeout_move != MOVE_UNDEFINED) {
        *result = Search_result();
        result->value = SCORE_MAX;
        result->policy = wipeout_move;
        result->depth = std::min(depth, max_depth);
        result->is_end_search = is_end_search;
        result->probability = SELECTIVITY_PERCENTAGE[mpc_level];
        result->nodes = 1;
        result->time = tim() - strt;
        result->nps = calc_nps(result->nodes, result->time);
        return;
    }
    const int root_legal_count = pop_count_ull(root_legal);
    const bool candidate_pure_mid_lazy_smp = USE_MID_ROOT_LAZY_SMP && !is_end_search && depth >= LAZY_SMP_MIN_MID_DEPTH && depth <= LAZY_SMP_MAX_PURE_MID_DEPTH && n_usable_threads >= LAZY_SMP_MIN_PURE_MID_THREADS;
    const int max_lazy_helpers = is_end_search ? LAZY_SMP_MAX_END_HELPER_THREADS : std::min(candidate_pure_mid_lazy_smp ? LAZY_SMP_MAX_MID_HELPER_THREADS : 0, n_usable_threads - 1);
    const int n_lazy_workers = use_multi_thread ? std::min(n_usable_threads, max_lazy_helpers + 1) : 1;
    const bool use_pure_mid_lazy_smp = candidate_pure_mid_lazy_smp && n_lazy_workers >= LAZY_SMP_MIN_PURE_MID_THREADS;
    const bool use_root_lazy_smp = USE_LAZY_SMP && n_lazy_workers >= 2 && (
        use_pure_mid_lazy_smp ||
        (is_end_search && depth >= LAZY_SMP_MIN_END_DEPTH && root_legal_count <= LAZY_SMP_END_HELPER_MAX_ROOT_MOVES)
    );
    const bool use_tree_parallel = use_multi_thread && !use_pure_mid_lazy_smp;

    std::vector<std::future<Lazy_smp_worker_result>> helper_tasks;
    bool helper_searching = true;
    if (use_root_lazy_smp) {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        for (int worker_idx = 1; worker_idx < n_lazy_workers && global_searching && search_cancellation_load(searching); ++worker_idx) {
#else
        for (int worker_idx = 1; worker_idx < n_lazy_workers && global_searching && *searching; ++worker_idx) {
#endif
            bool pushed = false;
            helper_tasks.emplace_back(thread_pool.push(thread_id, &pushed, std::bind(
                lazy_smp_worker, board, alpha, beta, depth, mpc_level, clogs, use_legal, worker_idx, thread_id, strt, &helper_searching, false, false, false
            )));
            if (!pushed) {
                helper_tasks.pop_back();
                break;
            }
        }
    }

    Lazy_smp_worker_result main_worker_result = lazy_smp_worker(board, alpha, beta, depth, mpc_level, clogs, use_legal, 0, thread_id, strt, searching, show_log, use_tree_parallel, use_root_lazy_smp && is_end_search);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    search_cancellation_store(&helper_searching, false);
#else
    helper_searching = false;
#endif
    std::vector<Lazy_smp_worker_result> worker_results;
    worker_results.emplace_back(main_worker_result);
    *result = main_worker_result.result;
    uint64_t helper_nodes = 0;
    int completed_helpers = 0;
    for (std::future<Lazy_smp_worker_result> &task: helper_tasks) {
        Lazy_smp_worker_result helper_result = task.get();
        helper_nodes += helper_result.nodes;
        completed_helpers += helper_result.completed_target;
        worker_results.emplace_back(helper_result);
        if (!main_worker_result.completed_target && helper_result.completed_target) {
            *result = helper_result.result;
        }
    }
    if (use_root_lazy_smp) {
        *result = lazy_smp_select_result(worker_results, *result);
    }
    result->nodes += helper_nodes;
    result->time = tim() - strt;
    result->nps = calc_nps(result->nodes, result->time);
    if (show_log && use_root_lazy_smp) {
        std::cerr << "lazy smp workers " << (helper_tasks.size() + 1)
                  << " completed_helpers " << completed_helpers
                  << " helper_n_nodes " << helper_nodes
                  << " whole_n_nodes " << result->nodes
                  << " whole_time " << result->time
                  << " whole_NPS " << result->nps << std::endl;
    }
#if USE_YBWC_SPLIT_STATISTICS
    if (is_end_search) {
        ybwc_split_stats_print();
    }
#endif
}

#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
struct AI_TL_Screen_Node_Budget {
    uint64_t nodes;
    uint64_t winner_reserve_nodes;
    uint64_t policy_verify_node_limit;

    uint64_t remaining(uint64_t used) const {
        return used < nodes ? nodes - used : 0ULL;
    }
};
#endif

#if EGAROUCID_GGS3_ROOT_WINNER_RECHECK_ENABLED
struct AI_TL_Root_Winner {
    int policy = MOVE_UNDEFINED;
    int depth = 0;
    double mpc = 0;
};

inline void ai_tl_ggs3_recheck_winner(Board &board, const std::vector<Clog_result> &clogs,
    const AI_TL_Root_Winner &challenger, Search_result *result, bool use_multi_thread,
    thread_id_t thread_id, uint64_t strt, std::chrono::steady_clock::time_point deadline,
    bool *searching, bool show_log
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
    , uint64_t recheck_nodes
#endif
) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const AI_TL_Root_Winner incumbent{result->policy, result->depth, result->probability};
    const int depth = incumbent.depth;
    uint64_t nodes = 0ULL;

    auto masked_value = [&](int move, int alpha, int beta, int &value) {
        if (Clock::now() >= deadline || !global_searching || !search_cancellation_load(searching)) {
            return false;
        }
        Search check(&board, MPC_93_LEVEL, use_multi_thread, false);
        check.thread_id = thread_id;
        check.tt_nonexact_bound_min_ply = 2;
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
        if (nodes >= recheck_nodes) return false;
        check.screen_node_limit = recheck_nodes - nodes;
#endif
        alignas(std::atomic_ref<bool>::required_alignment) bool checking = true;
        auto finished = Clock::time_point::max();
        auto task = std::async(std::launch::async, [&]() {
            const auto raw = first_nega_scout_legal(&check, alpha, beta, depth, false, clogs,
                                                    1ULL << move, strt, &checking);
            finished = Clock::now();
            return raw;
        });
        const bool ready = task.wait_until(deadline) == std::future_status::ready;
        if (!ready) search_cancellation_store(&checking, false);
        const auto raw = task.get();
        nodes += check.n_nodes;
        value = raw.first;
        return ready && finished <= deadline && global_searching && search_cancellation_load(searching)
            && raw.first != SCORE_UNDEFINED && raw.second == move;
    };

    const char *decision = "timeout";
    int challenger_value = SCORE_UNDEFINED;
    int incumbent_bound = SCORE_UNDEFINED;
    if (masked_value(challenger.policy, -SCORE_MAX, SCORE_MAX, challenger_value)) {
        if (challenger_value <= -SCORE_MAX) {
            decision = "keep";
        } else if (masked_value(incumbent.policy, challenger_value - 1, challenger_value, incumbent_bound)) {
            decision = "keep";
            if (incumbent_bound < challenger_value) {
                result->policy = challenger.policy;
                result->value = challenger_value;
                result->probability = SELECTIVITY_PERCENTAGE[MPC_93_LEVEL];
                decision = "replace";
            }
        }
    }
    result->nodes += nodes;
    result->time = tim() - strt;
    result->nps = calc_nps(result->nodes, result->time);
    if (show_log) {
        std::cerr << "ggs3-winner-recheck empties=" << HW2 - board.n_discs()
                  << " current=" << idx_to_coord(incumbent.policy) << "@" << incumbent.depth
                  << "/" << incumbent.mpc << "% remembered=" << idx_to_coord(challenger.policy)
                  << "@" << challenger.depth << "/" << challenger.mpc << "%"
                  << " compare=" << depth << "@93% result=" << decision
                  << " challenger_value=" << challenger_value << " incumbent_bound=" << incumbent_bound
                  << " nodes=" << nodes
                  << " used_ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count()
                  << std::endl;
    }
}
#endif

#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
void iterative_deepening_search_time_limit(Board board, int alpha, int beta, bool show_log, std::vector<Clog_result> clogs, uint64_t use_legal, bool use_multi_thread, thread_id_t thread_id, Search_result *result, uint64_t time_limit, bool *searching, AI_TL_Iteration_Diagnostics *diagnostics = nullptr, bool conservative_start = false, const AI_TL_Screen_Node_Budget *screen = nullptr) {
#else
void iterative_deepening_search_time_limit(Board board, int alpha, int beta, bool show_log, std::vector<Clog_result> clogs, uint64_t use_legal, bool use_multi_thread, thread_id_t thread_id, Search_result *result, uint64_t time_limit, bool *searching, AI_TL_Iteration_Diagnostics *diagnostics = nullptr, bool conservative_start = false) {
#endif
    const int n_usable_threads = thread_pool.get_max_thread_size(thread_id);
#if EGAROUCID_GGS3_S34_EXACT_CAP_ENABLED
    auto s34_exact_deadline = std::chrono::steady_clock::time_point::max();
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED || EGAROUCID_GGS3_E45_STEP98_ENABLED
    const auto main_steady_start = std::chrono::steady_clock::now();
#endif
    uint64_t strt = tim();
    result->value = SCORE_UNDEFINED;
    uint64_t fallback_legal = use_legal == LEGAL_UNDEFINED ? board.get_legal() : use_legal;
    if (fallback_legal) {
        uint64_t preferred = fallback_legal & 0x8100000000000081ULL;
        uint64_t candidates = preferred ? preferred : fallback_legal;
        result->policy = first_bit(&candidates);
        result->value = mid_evaluate(&board);
        result->depth = 0;
        result->is_end_search = false;
        result->probability = 0;
    }
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
    AI_TL_GGS3_E45_Step98 e45_step98;
#endif
    int main_depth = 1;
    int main_mpc_level = MPC_100_LEVEL;
    const int max_depth = HW2 - board.n_discs();
    if (show_log) {
        std::cerr << "thread pool size " << thread_pool.size() << " n_idle " << thread_pool.get_n_idle() << std::endl;
    }
#if EGAROUCID_EXACT100_ASPIRATION
    Root_prediction aspiration_predicted;
#else
    int aspiration_predicted = SCORE_UNDEFINED; // raw value of the previous completed main iteration
#endif
    int aspiration_researches = 0;
    bool policy_changed_before = true;
#if EGAROUCID_GGS3_ROOT_WINNER_RECHECK_ENABLED
    AI_TL_Root_Winner latest_winner, previous_winner;
    const bool recheck_eligible = max_depth >= 45 && max_depth <= 50;
#endif
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
    // Screening uses the ordinary standalone ladder with one worker.
    assert(!screen || (!use_multi_thread && diagnostics == nullptr));
#endif
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_KEEP_OLD_MPC_STEP) && EGAROUCID_GGS3_KEEP_OLD_MPC_STEP
    int ggs3_mid93_depth = 0;
    int ggs3_mid93_policy = MOVE_UNDEFINED;
#endif
#if EGAROUCID_TL_KEEP_MID_UNTIL_88
    Search_result first_endgame_mid_fallback;
    bool first_endgame_mid_pending = false;
#endif
#if IS_GGS_TOURNAMENT
    uint64_t conditional_match_reserve = 0ULL;
    uint64_t active_time_limit = time_limit;
    bool conditional_match_reserve_released = true;
    bool early_pair_exact_attempted = false;
    if (diagnostics != nullptr && diagnostics->enable_match_revalidation) {
        conditional_match_reserve = std::max<uint64_t>(
            1ULL,
            (uint64_t)((double)time_limit * AI_TL_GGS_MATCH_REVALIDATE_RESERVE_COE)
        );
        if (conditional_match_reserve < time_limit) {
            active_time_limit = time_limit - conditional_match_reserve;
            conditional_match_reserve_released = false;
        }
    }
#else
    const uint64_t active_time_limit = time_limit;
#endif
    uint64_t previous_iteration_time = 0;
#if EGAROUCID_TL_PREDICT_FIRST_ENDGAME && EGAROUCID_EARLY_ENDGAME_SCHEDULE
    // Compare successive MPC-74 midgame depths, not different selectivities.
    // The existing natural switch treats the final eight plies as endgame
    // savings; extrapolate the cost to that midgame depth before switching.
    int first_endgame_mid_depth = 0;
    uint64_t first_endgame_mid_msec = 0ULL;
    uint64_t first_endgame_mid_nodes = 0ULL;
    double first_endgame_growth = 2.0;
#endif
#if EGAROUCID_EARLY_ENDGAME_SCHEDULE || EGAROUCID_GGS3_ROOT_WINNER_RECHECK_ENABLED
    uint64_t previous_iteration_nodes = 0;
#endif
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    while (global_searching && (search_cancellation_load(searching)) && ((tim() - strt < active_time_limit) || main_depth <= 1)) {
#else
    while (global_searching && (*searching) && ((tim() - strt < active_time_limit) || main_depth <= 1)) {
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        if (ai_tl_ggs3_low_clock_limit(TIME_LIMIT_INF, diagnostics) == 0ULL) break;
#endif
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
        if (screen && screen->remaining(result->nodes) == 0ULL) break;
#endif
#if EGAROUCID_EARLY_ENDGAME_SCHEDULE || EGAROUCID_GGS3_ROOT_WINNER_RECHECK_ENABLED
        const uint64_t prior_iteration_time = previous_iteration_time;
        const uint64_t prior_iteration_nodes = previous_iteration_nodes;
#endif
        uint64_t elapsed_before_iteration = tim() - strt;
        if (conservative_start && main_depth > 1 && elapsed_before_iteration < active_time_limit) {
            const uint64_t remaining = active_time_limit - elapsed_before_iteration;
            const uint64_t min_remaining = std::max<uint64_t>(75ULL, previous_iteration_time * 3ULL + 20ULL);
            if (elapsed_before_iteration * 5ULL >= active_time_limit * 3ULL || remaining <= min_remaining) {
                break;
            }
        }
        const uint64_t iteration_start = tim();
        const uint64_t pv_extensions_before = get_pv_extension_count(thread_id);
        bool main_is_end_search = false;
        if (main_depth >= max_depth) {
            main_is_end_search = true;
            main_depth = max_depth;
        }
        bool main_is_complete_search = main_is_end_search && main_mpc_level == MPC_100_LEVEL;
#if IS_GGS_TOURNAMENT
        if (main_is_complete_search && diagnostics && diagnostics->skip_pair_retry()) {
            if (show_log) std::cerr << "ggs3-pair-no-retry target=" << diagnostics->timed_out_pair_target
                << " remaining_ms=" << get_this_search_time_limit(active_time_limit, tim() - strt) << std::endl;
            break;
        }
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
        const bool e45_iteration = e45_step98.active && main_is_end_search &&
            main_depth == 45 && main_mpc_level == MPC_98_LEVEL;
#endif
        // Clock10s may not override B1, even on a large remaining budget.
        if (main_is_end_search && !ai_endgame_mpc_level_allowed(max_depth, main_mpc_level)) {
            if (show_log) {
                std::cerr << "3min endgame limit n_empties " << max_depth
                          << " blocked " << SELECTIVITY_PERCENTAGE[main_mpc_level] << "%"
                          << " allowed " << SELECTIVITY_PERCENTAGE[ai_endgame_max_mpc_level(max_depth)] << "%"
                          << std::endl;
            }
            break;
        }
        if (show_log) {
            if (main_is_end_search) {
                std::cerr << "end ";
            } else{
                std::cerr << "mid ";
            }
            std::cerr << "depth " << main_depth << "@" << SELECTIVITY_PERCENTAGE[main_mpc_level] << "% " << std::flush;
        }
#if USE_YBWC_SPLIT_STATISTICS
        if (main_is_end_search) {
            ybwc_split_stats_reset();
        }
#endif
        Search main_search(&board, main_mpc_level, use_multi_thread, false);
        main_search.thread_id = thread_id;
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
        if (screen) main_search.screen_node_limit = screen->remaining(result->nodes);
#endif
        std::pair<int, int> id_result;
        bool search_success = false;
        bool main_searching = true;
        uint64_t time_limit_this_search = get_this_search_time_limit(active_time_limit, tim() - strt);
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        time_limit_this_search = ai_tl_ggs3_low_clock_limit(time_limit_this_search, diagnostics);
#endif
#if IS_GGS_TOURNAMENT
        uint64_t early_pair_probe_elapsed_this_iteration = 0ULL;
#endif
#if IS_GGS_TOURNAMENT
        const AI_TL_GGS_Early_Pair_Exact_Decision early_pair_exact_decision =
            ai_tl_ggs_early_pair_exact_decision(
                early_pair_exact_attempted || (diagnostics && diagnostics->skip_pair_retry()),
                main_is_end_search,
                main_is_complete_search,
                diagnostics,
                *result,
                time_limit_this_search,
                previous_iteration_time
            );
        if (early_pair_exact_decision.start && ai_endgame_mpc_level_allowed(max_depth, MPC_100_LEVEL)) {
            early_pair_exact_attempted = true;
            diagnostics->early_pair_exact_attempted = true;
            diagnostics->early_pair_exact_budget = early_pair_exact_decision.probe_budget;
            const uint64_t early_pair_start = tim();
            uint64_t early_pair_budget = early_pair_exact_decision.probe_budget;
            const int pair_win_target = ai_tl_ggs_pair_win_target(diagnostics->pair_value);
            if (show_log) {
                std::cerr << "early pair-exact start reason "
                          << (early_pair_exact_decision.confidence_ready ? "confidence" : "next-iteration-cost")
                          << " probe_budget " << early_pair_budget
                          << " fallback_reserve " << early_pair_exact_decision.fallback_reserve
                          << " predicted_next " << early_pair_exact_decision.predicted_next_iteration_time
                          << " ms" << std::endl;
                std::cerr << "early pair-win NWS target " << pair_win_target
                          << " budget " << early_pair_budget << " ms ";
            }

            AI_TL_GGS_Pair_Outcome_Proof win_proof;
            if (pair_win_target <= SCORE_MAX) {
                win_proof = ai_tl_ggs_pair_target_nws(
                    board,
                    pair_win_target,
                    early_pair_budget,
                    use_multi_thread,
                    thread_id,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    searching, diagnostics != nullptr ? &diagnostics->low_clock : nullptr
#else
                    searching
#endif
                );
            } else {
                win_proof.complete = true;
                win_proof.target = pair_win_target;
            }
            result->nodes += win_proof.nodes;
            result->time = tim() - strt;
            result->nps = calc_nps(result->nodes, result->time);
            if (show_log) {
                std::cerr << (win_proof.complete ? (win_proof.proved ? "proved" : "fail-low") : "terminated")
                          << " value " << win_proof.value
                          << " policy " << (is_valid_policy(win_proof.policy) ? idx_to_coord(win_proof.policy) : "undefined")
                          << " n_nodes " << win_proof.nodes
                          << " time " << win_proof.elapsed << " ms" << std::endl;
            }
            if (win_proof.timed_out) diagnostics->timed_out_pair_target = pair_win_target;
            if (win_proof.complete && win_proof.proved) {
                diagnostics->early_pair_exact_proved_outcome = AI_TL_GGS_EARLY_PAIR_PROVED_WIN;
                result->policy = win_proof.policy;
                result->value = win_proof.value;
                result->depth = max_depth;
                result->probability = 100;
                result->is_end_search = true;
                result->is_exact_lower_bound = true;
                break;
            }

            const uint64_t elapsed_after_win = tim() - early_pair_start;
            early_pair_budget = elapsed_after_win < early_pair_exact_decision.probe_budget ?
                early_pair_exact_decision.probe_budget - elapsed_after_win : 0ULL;
            if (win_proof.complete && early_pair_budget > 0ULL) {
                const int pair_draw_target = ai_tl_ggs_pair_draw_target(diagnostics->pair_value);
                if (show_log) {
                    std::cerr << "early pair-draw NWS target " << pair_draw_target
                              << " budget " << early_pair_budget << " ms ";
                }
                const AI_TL_GGS_Pair_Outcome_Proof draw_proof = ai_tl_ggs_pair_target_nws(
                    board,
                    pair_draw_target,
                    early_pair_budget,
                    use_multi_thread,
                    thread_id,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    searching, diagnostics != nullptr ? &diagnostics->low_clock : nullptr
#else
                    searching
#endif
                );
                result->nodes += draw_proof.nodes;
                result->time = tim() - strt;
                result->nps = calc_nps(result->nodes, result->time);
                if (show_log) {
                    std::cerr << (draw_proof.complete ? (draw_proof.proved ? "proved" : "fail-low") : "terminated")
                              << " value " << draw_proof.value
                              << " policy " << (is_valid_policy(draw_proof.policy) ? idx_to_coord(draw_proof.policy) : "undefined")
                              << " n_nodes " << draw_proof.nodes
                              << " time " << draw_proof.elapsed << " ms" << std::endl;
                }
                if (draw_proof.timed_out) diagnostics->timed_out_pair_target = pair_draw_target;
                if (draw_proof.complete && draw_proof.proved) {
                    diagnostics->early_pair_exact_proved_outcome = AI_TL_GGS_EARLY_PAIR_PROVED_DRAW;
                    result->policy = draw_proof.policy;
                    result->value = draw_proof.target;
                    result->depth = max_depth;
                    result->probability = 100;
                    result->is_end_search = true;
                    result->is_exact_lower_bound = false;
                    break;
                }
            }

            early_pair_probe_elapsed_this_iteration = tim() - early_pair_start;
            time_limit_this_search = get_this_search_time_limit(active_time_limit, tim() - strt);
            if (show_log) {
                std::cerr << "early pair-exact inconclusive; continue selective search budget "
                          << time_limit_this_search << " ms" << std::endl;
            }
        }

        if (
            ai_tl_ggs_should_replace_complete_search_with_pair_outcome_nws(
                main_is_complete_search,
                diagnostics,
                *result
            )
        ) {
            const uint64_t pair_outcome_start = tim();
            uint64_t pair_outcome_budget = time_limit_this_search;
            const int pair_win_target = ai_tl_ggs_pair_win_target(diagnostics->pair_value);
            if (show_log) {
                std::cerr << "pair-win NWS target "
                          << pair_win_target
                          << " budget " << pair_outcome_budget << " ms ";
            }
            AI_TL_GGS_Pair_Outcome_Proof win_proof;
            if (pair_win_target <= SCORE_MAX) {
                win_proof = ai_tl_ggs_pair_target_nws(
                    board,
                    pair_win_target,
                    pair_outcome_budget,
                    use_multi_thread,
                    thread_id,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    searching, diagnostics != nullptr ? &diagnostics->low_clock : nullptr
#else
                    searching
#endif
                );
            } else {
                win_proof.complete = true;
                win_proof.target = pair_win_target;
            }
            result->nodes += win_proof.nodes;
            result->time = tim() - strt;
            result->nps = calc_nps(result->nodes, result->time);
            if (win_proof.complete && win_proof.proved) {
                result->policy = win_proof.policy;
                result->value = win_proof.value;
                result->depth = max_depth;
                result->probability = 100;
                result->is_end_search = true;
                result->is_exact_lower_bound = true;
            }
            if (show_log) {
                std::cerr << (win_proof.complete ? (win_proof.proved ? "proved" : "fail-low") : "terminated")
                          << " value " << win_proof.value
                          << " policy " << (is_valid_policy(win_proof.policy) ? idx_to_coord(win_proof.policy) : "undefined")
                          << " n_nodes " << win_proof.nodes
                          << " time " << win_proof.elapsed << " ms" << std::endl;
            }
            if (!win_proof.complete || win_proof.proved) {
                break;
            }

            const uint64_t elapsed_after_win_nws = tim() - pair_outcome_start;
            pair_outcome_budget = elapsed_after_win_nws < time_limit_this_search ?
                time_limit_this_search - elapsed_after_win_nws : 0ULL;
            if (pair_outcome_budget == 0ULL) {
                break;
            }
            if (show_log) {
                std::cerr << "pair-draw NWS target "
                          << ai_tl_ggs_pair_draw_target(diagnostics->pair_value)
                          << " budget " << pair_outcome_budget << " ms ";
            }
            const AI_TL_GGS_Pair_Outcome_Proof draw_proof = ai_tl_ggs_pair_target_nws(
                board,
                ai_tl_ggs_pair_draw_target(diagnostics->pair_value),
                pair_outcome_budget,
                use_multi_thread,
                thread_id,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                searching, diagnostics != nullptr ? &diagnostics->low_clock : nullptr
#else
                searching
#endif
            );
            result->nodes += draw_proof.nodes;
            result->time = tim() - strt;
            result->nps = calc_nps(result->nodes, result->time);
            if (draw_proof.complete && draw_proof.proved) {
                result->policy = draw_proof.policy;
                // The preceding fail-low at draw_target + 1 is an upper bound,
                // while this fail-high is a matching lower bound. Together they
                // prove the exact root value and a policy attaining it.
                result->value = draw_proof.target;
                result->depth = max_depth;
                result->probability = 100;
                result->is_end_search = true;
                result->is_exact_lower_bound = false;
            }
            if (show_log) {
                std::cerr << (draw_proof.complete ? (draw_proof.proved ? "proved" : "fail-low") : "terminated")
                          << " value " << draw_proof.value
                          << " policy " << (is_valid_policy(draw_proof.policy) ? idx_to_coord(draw_proof.policy) : "undefined")
                          << " n_nodes " << draw_proof.nodes
                          << " time " << draw_proof.elapsed << " ms" << std::endl;
            }
            if (!draw_proof.complete || draw_proof.proved) {
                break;
            }

            const uint64_t elapsed_after_draw_nws = tim() - pair_outcome_start;
            pair_outcome_budget = elapsed_after_draw_nws < time_limit_this_search ?
                time_limit_this_search - elapsed_after_draw_nws : 0ULL;
            if (pair_outcome_budget == 0ULL) {
                break;
            }
            time_limit_this_search = pair_outcome_budget;
            if (show_log) {
                std::cerr << "pair-loss full-window fallback budget "
                          << time_limit_this_search << " ms ";
            }
        }
#endif
        aspiration_researches = 0;
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        time_limit_this_search = ai_tl_ggs3_low_clock_limit(time_limit_this_search, diagnostics);
        if (diagnostics != nullptr && diagnostics->low_clock.active && time_limit_this_search == 0ULL) break;
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        const auto f_deadline = ai_tl_ggs3_clock(diagnostics) != nullptr ?
            ai_tl_ggs3_clock(diagnostics)->wait_deadline(active_time_limit, main_steady_start) : std::chrono::steady_clock::time_point{};
#endif
#if EGAROUCID_GGS3_S34_EXACT_CAP_ENABLED
        // Pair-outcome proofs above retain their existing budgets and deadlines.
        const bool s34_exact_capped = main_is_complete_search &&
            s34_exact_deadline != std::chrono::steady_clock::time_point::max();
        auto s34_wait_deadline = s34_exact_deadline;
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        if (s34_exact_capped && ai_tl_ggs3_clock(diagnostics) != nullptr && ai_tl_ggs3_clock(diagnostics)->active) {
            s34_wait_deadline = std::min(s34_wait_deadline, f_deadline);
        }
#endif
        if (s34_exact_capped && std::chrono::steady_clock::now() >= s34_wait_deadline) break;
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
        if (e45_iteration) {
            if (std::chrono::steady_clock::now() >= e45_step98.deadline) {
                e45_step98.status = "deadline";
                if (show_log) std::cerr << std::endl;
                break;
            }
            e45_step98.started = true;
            e45_step98.status = "started";
        }
        auto e45_finished_at = std::chrono::steady_clock::time_point::max();
        std::future<std::pair<int, int>> f = e45_iteration ? std::async(std::launch::async, [&]() {
            const auto completed = first_nega_scout_legal_aspiration(&main_search, alpha, beta, aspiration_predicted,
                main_depth, main_is_end_search, clogs, use_legal, strt, &main_searching, &aspiration_researches);
            e45_finished_at = std::chrono::steady_clock::now();
            return completed;
        }) : std::async(std::launch::async, first_nega_scout_legal_aspiration, &main_search, alpha, beta, aspiration_predicted, main_depth, main_is_end_search, clogs, use_legal, strt, &main_searching, &aspiration_researches);
#else
        std::future<std::pair<int, int>> f = std::async(std::launch::async, first_nega_scout_legal_aspiration, &main_search, alpha, beta, aspiration_predicted, main_depth, main_is_end_search, clogs, use_legal, strt, &main_searching, &aspiration_researches);
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        time_limit_this_search = ai_tl_ggs3_low_clock_limit(time_limit_this_search, diagnostics);
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
        const auto e45_f_status = e45_iteration ? f.wait_until(e45_step98.deadline) :
#if EGAROUCID_GGS3_S34_EXACT_CAP_ENABLED
            s34_exact_capped ? f.wait_until(s34_wait_deadline) :
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
            (ai_tl_ggs3_clock(diagnostics) != nullptr && ai_tl_ggs3_clock(diagnostics)->active ?
                f.wait_until(f_deadline) : f.wait_for(std::chrono::milliseconds(time_limit_this_search)));
#else
            f.wait_for(std::chrono::milliseconds(time_limit_this_search));
#endif
        if (e45_f_status == std::future_status::ready) {
#elif EGAROUCID_GGS3_S34_EXACT_CAP_ENABLED
        const auto f_status = s34_exact_capped ? f.wait_until(s34_wait_deadline) :
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
            (ai_tl_ggs3_clock(diagnostics) != nullptr && ai_tl_ggs3_clock(diagnostics)->active ? f.wait_until(f_deadline) : f.wait_for(std::chrono::milliseconds(time_limit_this_search)));
#else
            f.wait_for(std::chrono::milliseconds(time_limit_this_search));
#endif
        if (f_status == std::future_status::ready) {
#elif EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        if ((ai_tl_ggs3_clock(diagnostics) != nullptr && ai_tl_ggs3_clock(diagnostics)->active ? f.wait_until(f_deadline) : f.wait_for(std::chrono::milliseconds(time_limit_this_search))) == std::future_status::ready) {
#else
        if (f.wait_for(std::chrono::milliseconds(time_limit_this_search)) == std::future_status::ready) {
#endif
            id_result = f.get();
            search_success = true;
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
            if (main_search.screen_node_interrupted) {
                search_success = false;
                if (show_log) std::cerr << "terminated node-budget" << std::endl;
            }
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
            if (e45_iteration) {
                e45_step98.candidate98 = id_result;
                search_success = e45_finished_at <= e45_step98.deadline &&
                    global_searching && search_cancellation_load(searching) &&
                    id_result.first != SCORE_UNDEFINED && is_valid_policy(id_result.second);
            }
#endif
#if EGAROUCID_EXACT100_ASPIRATION
            aspiration_predicted.record(id_result.first, id_result.second, main_is_end_search, main_mpc_level);
#else
            aspiration_predicted = id_result.first;
#endif
        } else {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            search_cancellation_store(&main_searching, false);
#else
            main_searching = false;
#endif
            try {
                (void)f.get();
            } catch (const std::exception &e) {
            }
            if (show_log) {
                std::cerr << "terminated " << tim() - strt << " ms"
                          << " pv_ext " << get_pv_extension_count(thread_id) - pv_extensions_before << std::endl;
            }
        }
        result->nodes += main_search.n_nodes;
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
        ybwc_stats_root_nodes.fetch_add(main_search.n_nodes, std::memory_order_relaxed);
        ybwc_stats_wasted_nodes.fetch_add(main_search.n_ybwc_wasted, std::memory_order_relaxed);
#endif
        result->time = tim() - strt;
        result->nps = calc_nps(result->nodes, result->time);
#if USE_YBWC_SPLIT_STATISTICS
        if (show_log && main_is_end_search && !search_success) {
            ybwc_split_stats_print();
        }
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
        if (e45_iteration && !search_success) {
            if (show_log && e45_f_status == std::future_status::ready) std::cerr << std::endl;
            e45_step98.status = global_searching && search_cancellation_load(searching) ? "deadline" : "stopped";
            e45_step98.restore(result);
            break;
        }
#endif
        uint64_t main_iteration_time = tim() - iteration_start;
#if IS_GGS_TOURNAMENT
        main_iteration_time = main_iteration_time > early_pair_probe_elapsed_this_iteration ?
            main_iteration_time - early_pair_probe_elapsed_this_iteration : 1ULL;
#endif
        previous_iteration_time = std::max<uint64_t>(1ULL, main_iteration_time);
#if EGAROUCID_EARLY_ENDGAME_SCHEDULE || EGAROUCID_GGS3_ROOT_WINNER_RECHECK_ENABLED
        previous_iteration_nodes = main_search.n_nodes;
#endif
#if IS_GGS_TOURNAMENT
        if (!search_success && !conditional_match_reserve_released) {
            const bool hold_reserve = ai_tl_ggs_should_hold_match_reserve(
                diagnostics,
                *result,
                main_depth,
                SELECTIVITY_PERCENTAGE[main_mpc_level]
            );
            if (hold_reserve) {
                diagnostics->reserve_held = true;
                diagnostics->reserved_time_msec = std::min<uint64_t>(
                    conditional_match_reserve,
                    get_this_search_time_limit(time_limit, tim() - strt)
                );
                if (show_log) {
                    std::cerr << "ggs match-boundary reserve held " << diagnostics->reserved_time_msec
                              << " ms oscillation " << diagnostics->policy_oscillation
                              << " next_selectivity_incomplete " << diagnostics->next_selectivity_incomplete
                              << " pair_sum " << diagnostics->pair_value + result->value << std::endl;
                }
                break;
            }
            conditional_match_reserve_released = true;
            active_time_limit = time_limit;
            if (show_log) {
                std::cerr << "ggs match-boundary reserve released " << conditional_match_reserve << " ms" << std::endl;
            }
            continue;
        }
#endif
        if (search_success) {
            Search_result previous_result = *result;
#if EGAROUCID_TL_KEEP_MID_UNTIL_88
            if (main_is_end_search && id_result.first != SCORE_UNDEFINED) {
                if (main_mpc_level >= MPC_88_LEVEL) {
                    first_endgame_mid_pending = false;
                } else if (main_mpc_level == MPC_74_LEVEL && max_depth >= 37 && max_depth <= 44 &&
                    !previous_result.is_end_search && previous_result.depth > 0 &&
                    is_valid_policy(previous_result.policy) &&
                    (use_legal & (1ULL << previous_result.policy)) &&
                    previous_result.policy != id_result.second) {
                    first_endgame_mid_fallback = previous_result;
                    first_endgame_mid_pending = true;
                }
            }
#endif
            bool verify_timeout = false;
            bool keep_previous_on_verify_timeout = false;
            bool skip_policy_change_verify = false;
            std::string verify_log;
#if IS_GGS_TOURNAMENT
            bool policy_change_verify_attempted = false;
            bool policy_change_previous_probe_complete = false;
            bool policy_change_previous_complete = false;
            bool policy_change_new_complete = false;
            int policy_change_previous_policy = MOVE_UNDEFINED;
            int policy_change_new_policy = MOVE_UNDEFINED;
            int policy_change_previous_value = SCORE_UNDEFINED;
            int policy_change_previous_probe_value = SCORE_UNDEFINED;
            int policy_change_new_value = SCORE_UNDEFINED;
            uint64_t policy_change_verify_budget = 0ULL;
            uint64_t policy_change_verify_elapsed = 0ULL;
#endif
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
            bool verify_rescue_active = false;
            auto verify_timeout_decision = [&]() {
                return ai_tl_ggs3_verify_timeout_decision(time_limit, max_depth, main_depth, main_mpc_level,
                    main_is_end_search, previous_result, id_result.first, use_legal,
                    policy_change_new_complete, policy_change_new_value,
                    policy_change_previous_probe_complete, policy_change_previous_probe_value
#if defined(EGAROUCID_GGS3_KEEP_OLD_MPC_STEP) && EGAROUCID_GGS3_KEEP_OLD_MPC_STEP
                    , ggs3_mid93_depth, ggs3_mid93_policy
#endif
                );
            };
#endif
#if IS_GGS_TOURNAMENT
            if (
                ai_tl_ggs_should_keep_high_confidence_previous(
                    max_depth,
                    main_depth,
                    main_mpc_level,
                    main_is_complete_search,
                    main_is_end_search,
                    previous_result,
                    id_result.first,
                    id_result.second,
                    use_legal
                )
            ) {
                std::ostringstream ss;
                ss << " high-conf-stick "
                   << idx_to_coord(previous_result.policy) << "=" << previous_result.value
                   << "@" << previous_result.depth << "/" << previous_result.probability << "% "
                   << idx_to_coord(id_result.second) << "=" << id_result.first
                   << "@" << main_depth << "/" << SELECTIVITY_PERCENTAGE[main_mpc_level] << "%";
                verify_log = ss.str();
                id_result = std::make_pair(previous_result.value, previous_result.policy);
                skip_policy_change_verify = true;
            }
#endif
            if (
                !skip_policy_change_verify &&
                !main_is_complete_search &&
                main_depth >= AI_TL_POLICY_CHANGE_VERIFY_MIN_DEPTH &&
                main_mpc_level < MPC_100_LEVEL &&
                is_valid_policy(result->policy) &&
                is_valid_policy(id_result.second) &&
                result->policy != id_result.second &&
                (use_legal & (1ULL << result->policy)) &&
                (use_legal & (1ULL << id_result.second))
            ) {
                uint_fast8_t verify_mpc_level = get_ai_tl_policy_change_verify_mpc_level(main_depth, main_mpc_level);
                if (main_is_end_search) {
                    verify_mpc_level = std::min(verify_mpc_level, ai_endgame_max_mpc_level(max_depth));
                }
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
                if (e45_iteration) verify_mpc_level = MPC_98_LEVEL;
#endif
                int previous_policy = result->policy;
                int new_policy = id_result.second;
                int previous_value = SCORE_UNDEFINED;
                int new_value = SCORE_UNDEFINED;
#if IS_GGS_TOURNAMENT
                policy_change_verify_attempted = true;
                policy_change_previous_policy = previous_policy;
                policy_change_new_policy = new_policy;
#endif
                uint64_t policy_verify_nodes = 0ULL;
                bool verify_searching = true;
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                const auto low_verify_start = std::chrono::steady_clock::now();
#endif
#if IS_GGS_TOURNAMENT
                uint64_t verify_budget = std::min<uint64_t>(
                    get_this_search_time_limit(active_time_limit, tim() - strt),
                    std::min<uint64_t>(
                        AI_TL_GGS_POLICY_CHANGE_VERIFY_MAX_TIME,
                        (uint64_t)((double)active_time_limit * AI_TL_GGS_POLICY_CHANGE_VERIFY_TIME_COE)
                    )
                );
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
                const auto verify_steady_start = std::chrono::steady_clock::now();
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
                if (e45_iteration) verify_budget = e45_step98.remaining(std::chrono::steady_clock::now());
#endif
                uint64_t verify_strt = tim();
                policy_change_verify_budget = verify_budget;
                uint64_t time_limit_verify = get_this_search_time_limit(verify_budget, tim() - verify_strt);
#else
                uint64_t time_limit_verify = get_this_search_time_limit(time_limit, tim() - strt);
#endif
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
                const auto normal_verify_deadline = verify_steady_start + std::chrono::milliseconds(verify_budget);
                auto begin_verify_rescue = [&]() {
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
                    if (e45_iteration) return false;
#endif
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                    if (diagnostics == nullptr || !global_searching || !search_cancellation_load(searching)) return false;
#else
                    if (diagnostics == nullptr || !global_searching || !*searching) return false;
#endif
                    const auto decision = verify_timeout_decision();
                    if (decision.keep_old || decision.use_main_end) return false;
                    verify_rescue_active = diagnostics->verify_rescue.begin(
                        verify_strt + verify_budget, normal_verify_deadline, tim());
                    return verify_rescue_active;
                };
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                const auto low_verify_deadline = ai_tl_ggs3_clock(diagnostics) != nullptr ?
                    std::min(ai_tl_ggs3_clock(diagnostics)->wait_deadline(verify_budget, low_verify_start),
                        ai_tl_ggs3_clock(diagnostics)->wait_deadline(active_time_limit, main_steady_start)) :
                    std::chrono::steady_clock::time_point{};
#endif
                auto run_policy_verify = [&](int verify_alpha, int verify_beta, int policy, int *value) {
#if IS_GGS_TOURNAMENT
                    time_limit_verify = get_this_search_time_limit(verify_budget, tim() - verify_strt);
#else
                    time_limit_verify = get_this_search_time_limit(time_limit, tim() - strt);
#endif
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
                    // The offline replay converts the per-recheck time cap to
                    // nodes so host scheduling cannot change the cutoff.
                    if (screen) time_limit_verify = get_this_search_time_limit(active_time_limit, tim() - strt);
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    time_limit_verify = ai_tl_ggs3_low_clock_limit(time_limit_verify, diagnostics);
#endif
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
                    if (verify_rescue_active || (time_limit_verify == 0ULL && begin_verify_rescue())) {
                        time_limit_verify = diagnostics->verify_rescue.remaining(tim());
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                        time_limit_verify = ai_tl_ggs3_low_clock_limit(time_limit_verify, diagnostics);
#endif
                    }
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
                    if (e45_iteration) {
                        time_limit_verify = e45_step98.remaining(std::chrono::steady_clock::now());
                        if (time_limit_verify == 0ULL || !global_searching || !search_cancellation_load(searching)) return false;
                    }
#endif
                    if (time_limit_verify == 0ULL) {
                        return false;
                    }
                    // Isolate per-candidate killer/history state.  At the root
                    // and forced candidate child, exact TT values remain usable
                    // but one-sided bounds do not decide the verification.
                    Search candidate_verify_search(&board, verify_mpc_level, use_multi_thread, false);
                    candidate_verify_search.thread_id = thread_id;
                    candidate_verify_search.tt_nonexact_bound_min_ply = 2;
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
                    if (screen) {
                        if (policy_verify_nodes >= screen->policy_verify_node_limit) return false;
                        candidate_verify_search.screen_node_limit = std::min(
                            screen->remaining(result->nodes + policy_verify_nodes),
                            screen->policy_verify_node_limit - policy_verify_nodes);
                        if (candidate_verify_search.screen_node_limit == 0ULL) return false;
                    }
#endif
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
                    const bool rescue_eligible = diagnostics != nullptr && diagnostics->verify_rescue.eligible;
                    auto verify_f_deadline = verify_rescue_active ? diagnostics->verify_rescue.deadline : normal_verify_deadline;
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    if (ai_tl_ggs3_clock(diagnostics) != nullptr && ai_tl_ggs3_clock(diagnostics)->active) {
                        verify_f_deadline = verify_rescue_active ?
                            std::min(verify_f_deadline, ai_tl_ggs3_clock(diagnostics)->steady_deadline) : low_verify_deadline;
                    }
#endif
#elif EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    const auto verify_f_deadline = low_verify_deadline;
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
                    auto e45_verify_finished_at = std::chrono::steady_clock::time_point::max();
                    std::future<std::pair<int, int>> verify_f = e45_iteration ? std::async(std::launch::async, [&]() {
                        const auto completed = first_nega_scout_legal(&candidate_verify_search, verify_alpha, verify_beta,
                            main_depth, main_is_end_search, clogs, 1ULL << policy, strt, &verify_searching);
                        e45_verify_finished_at = std::chrono::steady_clock::now();
                        return completed;
                    }) : std::async(
#else
                    std::future<std::pair<int, int>> verify_f = std::async(
#endif
                        std::launch::async,
                        first_nega_scout_legal,
                        &candidate_verify_search,
                        verify_alpha,
                        verify_beta,
                        main_depth,
                        main_is_end_search,
                        clogs,
                        1ULL << policy,
                        strt,
                        &verify_searching
                    );
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    time_limit_verify = ai_tl_ggs3_low_clock_limit(time_limit_verify, diagnostics);
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
                    const auto e45_verify_status = e45_iteration ? verify_f.wait_until(e45_step98.deadline) :
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
                        rescue_eligible ? verify_f.wait_until(verify_f_deadline) :
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                        (ai_tl_ggs3_clock(diagnostics) != nullptr && ai_tl_ggs3_clock(diagnostics)->active ?
                            verify_f.wait_until(verify_f_deadline) : verify_f.wait_for(std::chrono::milliseconds(time_limit_verify)));
#else
                        verify_f.wait_for(std::chrono::milliseconds(time_limit_verify));
#endif
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
                    auto verify_status = e45_verify_status;
                    if (verify_status != std::future_status::ready && !verify_rescue_active && begin_verify_rescue()) {
                        auto rescue_deadline = diagnostics->verify_rescue.deadline;
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                        if (ai_tl_ggs3_clock(diagnostics) != nullptr && ai_tl_ggs3_clock(diagnostics)->active) {
                            rescue_deadline = std::min(rescue_deadline, ai_tl_ggs3_clock(diagnostics)->steady_deadline);
                        }
#endif
                        verify_status = verify_f.wait_until(rescue_deadline);
                    }
                    if (verify_status == std::future_status::ready) {
#else
                    if (e45_verify_status == std::future_status::ready) {
#endif
#elif EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
                    auto verify_status = rescue_eligible ? verify_f.wait_until(verify_f_deadline) :
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                        (ai_tl_ggs3_clock(diagnostics) != nullptr && ai_tl_ggs3_clock(diagnostics)->active ?
                            verify_f.wait_until(verify_f_deadline) : verify_f.wait_for(std::chrono::milliseconds(time_limit_verify)));
#else
                        verify_f.wait_for(std::chrono::milliseconds(time_limit_verify));
#endif
                    if (verify_status != std::future_status::ready && !verify_rescue_active && begin_verify_rescue()) {
                        // Continue the same live task; completed earlier comparisons stay intact.
                        auto rescue_deadline = diagnostics->verify_rescue.deadline;
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                        if (ai_tl_ggs3_clock(diagnostics) != nullptr && ai_tl_ggs3_clock(diagnostics)->active) {
                            rescue_deadline = std::min(rescue_deadline, ai_tl_ggs3_clock(diagnostics)->steady_deadline);
                        }
#endif
                        verify_status = verify_f.wait_until(rescue_deadline);
                    }
                    if (verify_status == std::future_status::ready) {
#elif EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    if ((ai_tl_ggs3_clock(diagnostics) != nullptr && ai_tl_ggs3_clock(diagnostics)->active ? verify_f.wait_until(verify_f_deadline) : verify_f.wait_for(std::chrono::milliseconds(time_limit_verify))) == std::future_status::ready) {
#else
                    if (verify_f.wait_for(std::chrono::milliseconds(time_limit_verify)) == std::future_status::ready) {
#endif
                        *value = verify_f.get().first;
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
                        if (candidate_verify_search.screen_node_interrupted) {
                            policy_verify_nodes += candidate_verify_search.n_nodes;
                            return false;
                        }
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
                        if (e45_iteration && (e45_verify_finished_at > e45_step98.deadline ||
                                !global_searching || !search_cancellation_load(searching) || *value == SCORE_UNDEFINED)) {
                            policy_verify_nodes += candidate_verify_search.n_nodes;
                            return false;
                        }
                        if (e45_iteration) e45_finished_at = e45_verify_finished_at;
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
                        if (search_cancellation_load(&verify_searching) && global_searching && *value != SCORE_UNDEFINED) {
#else
                        if (verify_searching && global_searching && *value != SCORE_UNDEFINED) {
#endif
                            report_search_progress(main_depth, SELECTIVITY_PERCENTAGE[verify_mpc_level], *value);
                        }
                        policy_verify_nodes += candidate_verify_search.n_nodes;
                        return true;
                    }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                    search_cancellation_store(&verify_searching, false);
#else
                    verify_searching = false;
#endif
                    try {
                        (void)verify_f.get();
                    } catch (const std::exception &e) {
                    }
                    policy_verify_nodes += candidate_verify_search.n_nodes;
                    return false;
                };

                // Verify the provisional PV first.  If the previous move
                // fails low against it in a null window, no second full-window
                // search is needed.  A fail high is resolved by a full-window
                // search of the previous move.
                bool previous_probe_completed = false;
                int previous_probe_value = SCORE_UNDEFINED;
                if (run_policy_verify(alpha, beta, new_policy, &new_value)) {
#if IS_GGS_TOURNAMENT
                    policy_change_new_complete = true;
                    policy_change_new_value = new_value;
#endif
                    if (new_value >= SCORE_MAX) {
                        id_result = std::make_pair(new_value, new_policy);
                    } else if (run_policy_verify(new_value, new_value + 1, previous_policy, &previous_probe_value)) {
                        previous_probe_completed = true;
#if IS_GGS_TOURNAMENT
                        policy_change_previous_probe_complete = true;
                        policy_change_previous_probe_value = previous_probe_value;
#endif
                        if (previous_probe_value <= new_value) {
                            id_result = std::make_pair(new_value, new_policy);
                        } else if (run_policy_verify(alpha, beta, previous_policy, &previous_value)) {
#if IS_GGS_TOURNAMENT
                            policy_change_previous_complete = true;
                            policy_change_previous_value = previous_value;
#endif
                            if (new_value >= previous_value) {
                                id_result = std::make_pair(new_value, new_policy);
                            } else {
                                id_result = std::make_pair(previous_value, previous_policy);
                            }
                        } else {
                            verify_timeout = true;
                        }
                    } else {
                        verify_timeout = true;
                    }
                } else {
                    verify_timeout = true;
                }
#if IS_GGS_TOURNAMENT
                policy_change_verify_elapsed = tim() - verify_strt;
#endif
                if (!verify_timeout) {
                    std::ostringstream ss;
                    ss << " verify@" << SELECTIVITY_PERCENTAGE[verify_mpc_level] << "% "
                       << idx_to_coord(new_policy) << "=" << new_value << " ";
                    if (!previous_probe_completed) {
                        ss << idx_to_coord(previous_policy) << "=not-needed";
                    } else if (previous_probe_value <= new_value) {
                        ss << idx_to_coord(previous_policy) << "<=" << previous_probe_value << "(nws)";
                    } else {
                        ss << idx_to_coord(previous_policy) << "=" << previous_value << "(full)";
                    }
                    ss << "->" << idx_to_coord(id_result.second);
                    verify_log = ss.str();
                }
                result->nodes += policy_verify_nodes;
                result->time = tim() - strt;
                result->nps = calc_nps(result->nodes, result->time);
            }
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
            // The opt-in step commits only after every required comparison completes.
            if (e45_iteration && (verify_timeout || e45_finished_at > e45_step98.deadline ||
                    !global_searching || !search_cancellation_load(searching))) {
                if (show_log) std::cerr << std::endl;
                e45_step98.status = global_searching && search_cancellation_load(searching) ? "deadline" : "stopped";
                e45_step98.restore(result);
                break;
            }
#endif
            if (verify_timeout) {
#if IS_GGS_TOURNAMENT
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
                const auto timeout_decision = verify_timeout_decision();
                const bool use_main_end_fallback = timeout_decision.use_main_end;
#else
                const bool use_main_end_fallback = ai_tl_ggs_should_use_main_on_verify_timeout(
                    main_is_end_search,
                    previous_result.is_end_search,
                    SELECTIVITY_PERCENTAGE[main_mpc_level],
                    previous_result.probability,
                    policy_change_new_complete,
                    policy_change_previous_probe_complete,
                    policy_change_previous_probe_value,
                    policy_change_new_value
                );
#endif
                if (use_main_end_fallback && policy_change_new_complete) {
                    id_result = std::make_pair(policy_change_new_value, policy_change_new_policy);
                }
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
#if defined(EGAROUCID_GGS3_KEEP_OLD_MPC_STEP) && EGAROUCID_GGS3_KEEP_OLD_MPC_STEP
                const bool ggs3_keep_old = timeout_decision.keep_old_mpc_step;
#endif
                if (timeout_decision.keep_old) {
#else
                const bool can_keep_previous_on_verify_timeout =
                    !use_main_end_fallback &&
                    ai_tl_ggs_can_keep_previous_on_verify_timeout(
                        time_limit,
                        previous_result.probability,
                        previous_result.depth,
                        main_depth
                    );
#if IS_GGS_3MIN && defined(EGAROUCID_GGS3_KEEP_OLD_MPC_STEP) && EGAROUCID_GGS3_KEEP_OLD_MPC_STEP
                // Only the 74 -> 88 step is added. Higher prior selectivity
                // is already covered by the existing timeout rule.
                const bool ggs3_keep_old =
                    !can_keep_previous_on_verify_timeout &&
                    !main_is_end_search && !previous_result.is_end_search &&
                    max_depth >= EGAROUCID_GGS3_KEEP_OLD_MIN_N_EMPTY &&
                    max_depth <= EGAROUCID_GGS3_KEEP_OLD_MAX_N_EMPTY &&
                    previous_result.depth == main_depth &&
                    previous_result.probability == SELECTIVITY_PERCENTAGE[MPC_74_LEVEL] &&
                    main_mpc_level == MPC_88_LEVEL &&
                    !policy_change_new_complete &&
                    id_result.first <= previous_result.value &&
                    ggs3_mid93_depth == main_depth - 1 &&
                    ggs3_mid93_policy == previous_result.policy;
#endif
                if (
#if IS_GGS_3MIN && defined(EGAROUCID_GGS3_KEEP_OLD_MPC_STEP) && EGAROUCID_GGS3_KEEP_OLD_MPC_STEP
                    (can_keep_previous_on_verify_timeout || ggs3_keep_old) &&
#else
                    can_keep_previous_on_verify_timeout &&
#endif
                    is_valid_policy(previous_result.policy) &&
                    (use_legal & (1ULL << previous_result.policy)) &&
                    previous_result.value != SCORE_UNDEFINED &&
                    id_result.first <= previous_result.value + AI_TL_VERIFY_TIMEOUT_KEEP_MARGIN
                ) {
#endif
                    const uint64_t accumulated_nodes = result->nodes;
                    const uint64_t elapsed = tim() - strt;
                    const uint64_t nps = calc_nps(accumulated_nodes, elapsed);
                    *result = previous_result;
                    result->nodes = accumulated_nodes;
                    result->time = elapsed;
                    result->nps = nps;
                    keep_previous_on_verify_timeout = true;
                    verify_log = " verify-timeout-keep-previous";
                } else if (use_main_end_fallback) {
                    verify_log = " verify-timeout-use-main-end-strength";
                } else {
                    verify_log = " verify-timeout-use-main";
                }
                if (show_log && policy_change_verify_attempted) {
                    std::cerr << "policy-change verify-timeout"
                              << " old=" << idx_to_coord(policy_change_previous_policy)
                              << " prior=" << previous_result.value
                              << "@" << previous_result.depth << "/" << previous_result.probability << "%"
                              << " nws=" << policy_change_previous_probe_complete;
                    if (policy_change_previous_probe_complete) {
                        std::cerr << " bound=" << policy_change_previous_probe_value;
                    }
                    std::cerr << " full=" << policy_change_previous_complete;
                    if (policy_change_previous_complete) {
                        std::cerr << " value=" << policy_change_previous_value;
                    }
                    std::cerr << " new=" << idx_to_coord(policy_change_new_policy)
                              << " main=" << id_result.first
                              << "@" << main_depth << "/" << SELECTIVITY_PERCENTAGE[main_mpc_level] << "%"
                              << " end=" << main_is_end_search
                              << " full=" << policy_change_new_complete;
                    if (policy_change_new_complete) {
                        std::cerr << " value=" << policy_change_new_value;
                    }
                    std::cerr << " budget=" << policy_change_verify_budget
                              << " elapsed=" << policy_change_verify_elapsed
                              << " decision="
                              << (keep_previous_on_verify_timeout ? "keep-old" : (use_main_end_fallback ? "use-main-end-strength" : "use-main"))
                              << std::endl;
                }
#if IS_GGS_3MIN && defined(EGAROUCID_GGS3_KEEP_OLD_MPC_STEP) && EGAROUCID_GGS3_KEEP_OLD_MPC_STEP
                if (show_log && ggs3_keep_old && keep_previous_on_verify_timeout) {
                    std::cerr << "ggs3-keep-old n_empties " << max_depth
                              << " depth " << main_depth << " mpc 74->88"
                              << " old=" << idx_to_coord(previous_result.policy)
                              << " prior=" << previous_result.value
                              << " new=" << idx_to_coord(policy_change_new_policy)
                              << " main=" << id_result.first
                              << " previous93_depth=" << ggs3_mid93_depth << std::endl;
                }
#endif
#else
                break;
#endif
            }
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
            if (show_log && verify_rescue_active) {
                std::cerr << "ggs3-verify-rescue n_empties=" << max_depth
                          << " r0_ms=" << diagnostics->verify_rescue.r0_msec
                          << " extra_ms=" << diagnostics->verify_rescue.extra_msec
                          << " result=" << (verify_timeout ? "timeout" : "completed")
                          << " old=" << idx_to_coord(policy_change_previous_policy)
                          << " new=" << idx_to_coord(policy_change_new_policy)
                          << " chosen=" << idx_to_coord(keep_previous_on_verify_timeout ? previous_result.policy : id_result.second)
                          << std::endl;
            }
#endif
            bool policy_changed = false;
            if (!keep_previous_on_verify_timeout) {
                if (result->value != SCORE_UNDEFINED && !main_is_end_search) {
                    double n_value = (0.9 * result->value + 1.1 * id_result.first) / 2.0;
                    result->value = round(n_value);
                } else{
                    result->value = id_result.first;
                }
                policy_changed = result->policy != id_result.second;
                result->policy = id_result.second;
                result->depth = main_depth;
                result->is_end_search = main_is_end_search;
                result->probability = SELECTIVITY_PERCENTAGE[main_mpc_level];
            }
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
            if (diagnostics != nullptr && diagnostics->enable_e45_step98 && !verify_timeout &&
                    main_is_end_search && main_depth == 45 && main_mpc_level == MPC_93_LEVEL &&
                    result->depth == 45 && result->probability == SELECTIVITY_PERCENTAGE[MPC_93_LEVEL] &&
                    result->value != SCORE_UNDEFINED) {
                const auto completed93_at = std::chrono::steady_clock::now();
                e45_step98.observed93 = true;
                e45_step98.completed93_msec = static_cast<uint64_t>(std::chrono::duration_cast<
                    std::chrono::milliseconds>(completed93_at - main_steady_start).count());
                e45_step98.saved93 = *result;
                e45_step98.status = ai_tl_ggs3_e45_step98_reason(true, max_depth,
                    diagnostics->e45_clock_msec, main_steady_start, completed93_at);
                e45_step98.active = ai_tl_ggs3_e45_step98_can_start(true, max_depth,
                    diagnostics->e45_clock_msec, main_steady_start, completed93_at);
                if (e45_step98.active) {
                    e45_step98.deadline = ai_tl_ggs3_e45_step98_deadline(completed93_at, main_steady_start, active_time_limit);
                    e45_step98.status = "deadline";
                }
            }
#endif
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_KEEP_OLD_MPC_STEP) && EGAROUCID_GGS3_KEEP_OLD_MPC_STEP
            if (!main_is_end_search && main_mpc_level == MPC_93_LEVEL &&
                !keep_previous_on_verify_timeout) {
                ggs3_mid93_depth = main_depth;
                ggs3_mid93_policy = result->policy;
            }
#endif
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            if (global_searching && search_cancellation_load(searching) && id_result.first != SCORE_UNDEFINED) {
#else
            if (global_searching && *searching && id_result.first != SCORE_UNDEFINED) {
#endif
                report_search_progress(result->depth, result->probability, result->value);
            }
            if (show_log) {
                std::cerr << "value " << result->value << " (raw " << id_result.first << ") policy " << idx_to_coord(result->policy) << verify_log << " n_nodes " << result->nodes << " time " << result->time << " NPS " << result->nps
                          << " pv_ext " << get_pv_extension_count(thread_id) - pv_extensions_before
#if EGAROUCID_ROOT_ASPIRATION
                          << " asp_re " << aspiration_researches
#endif
                          << std::endl;
            }
#if EGAROUCID_GGS3_S34_EXACT_CAP_ENABLED
            if (diagnostics != nullptr && diagnostics->enable_s34_exact_cap && max_depth == 34 &&
                main_is_end_search && main_mpc_level == MPC_999_LEVEL &&
                result->depth == max_depth && result->probability == SELECTIVITY_PERCENTAGE[MPC_999_LEVEL] &&
                result->value != SCORE_UNDEFINED) {
                const auto s34_completed_at = std::chrono::steady_clock::now();
                const uint64_t s34_completed_elapsed = tim() - strt;
                uint64_t s34_old_remaining = get_this_search_time_limit(active_time_limit, s34_completed_elapsed);
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                s34_old_remaining = ai_tl_ggs3_low_clock_limit(s34_old_remaining, diagnostics);
#endif
                const uint64_t s34_new_remaining = std::min<uint64_t>(s34_old_remaining, EGAROUCID_GGS3_S34_EXACT_CAP_MSEC);
                s34_exact_deadline = s34_completed_at + std::chrono::milliseconds(s34_new_remaining);
                if (show_log) {
                    std::cerr << "ggs3-s34-exact-cap n_empties=" << max_depth
                              << " completed_ms=" << s34_completed_elapsed
                              << " old_remaining_ms=" << s34_old_remaining
                              << " new_remaining_ms=" << s34_new_remaining
                              << " shortened=" << (s34_new_remaining < s34_old_remaining) << std::endl;
                }
            }
#endif
#if USE_YBWC_SPLIT_STATISTICS
            if (show_log && main_is_end_search) {
                ybwc_split_stats_print();
            }
#endif
#if IS_GGS_TOURNAMENT
            ai_tl_record_recent_policy(diagnostics, result->policy);
#endif
#if EGAROUCID_GGS3_ROOT_WINNER_RECHECK_ENABLED
            if (recheck_eligible && !main_is_end_search && !keep_previous_on_verify_timeout &&
                id_result.first != SCORE_UNDEFINED && is_valid_policy(result->policy) &&
                result->probability >= SELECTIVITY_PERCENTAGE[MPC_88_LEVEL]) {
                if (result->policy != latest_winner.policy) previous_winner = latest_winner;
                latest_winner = {result->policy, result->depth, result->probability};
            }
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
            if (e45_iteration) {
                e45_step98.candidate98 = id_result;
                e45_step98.status = "completed";
                break; // Exactly one extra selectivity step; never advance to 99%.
            }
#endif
            uint64_t legal_without_bestmove = use_legal ^ (1ULL << result->policy);
            if (
                AI_TL_USE_EARLY_BREAK &&
                (!main_is_end_search && main_depth >= 29 && main_depth <= 30) &&
                max_depth >= 44 &&
                !policy_changed &&
                !policy_changed_before &&
                main_mpc_level == MPC_74_LEVEL &&
                legal_without_bestmove != 0
            ) {
                int nws_alpha = result->value - AI_TL_EARLY_BREAK_THRESHOLD;
                if (nws_alpha >= -SCORE_MAX) {
                    uint_fast8_t early_break_mpc_level = std::max<uint_fast8_t>(main_mpc_level, (uint_fast8_t)get_ai_tl_early_break_mpc_level(main_depth));
                    Search nws_search(&board, early_break_mpc_level, use_multi_thread, false);
                    nws_search.thread_id = thread_id;
                    bool nws_searching = true;
                    if (show_log) {
                        std::cerr << "trying early break@" << SELECTIVITY_PERCENTAGE[early_break_mpc_level] << "% [" << nws_alpha << ", " << nws_alpha + 1 << "] ";
                    }
                    uint64_t time_limit_nws = get_this_search_time_limit(time_limit, tim() - strt);
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    time_limit_nws = ai_tl_ggs3_low_clock_limit(time_limit_nws, diagnostics);
                    if (diagnostics != nullptr && diagnostics->low_clock.active && time_limit_nws == 0ULL) break;
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    const auto nws_f_deadline = ai_tl_ggs3_clock(diagnostics) != nullptr ?
                        ai_tl_ggs3_clock(diagnostics)->wait_deadline(time_limit, main_steady_start) : std::chrono::steady_clock::time_point{};
#endif
                    std::future<std::pair<int, int>> nws_f = std::async(std::launch::async, first_nega_scout_legal, &nws_search, nws_alpha, nws_alpha + 1, main_depth, main_is_end_search, clogs, legal_without_bestmove, strt, &nws_searching);
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    time_limit_nws = ai_tl_ggs3_low_clock_limit(time_limit_nws, diagnostics);
#endif
                    int nws_value = SCORE_INF;
                    int nws_move = MOVE_NOMOVE;
                    bool nws_success = false;
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    if ((ai_tl_ggs3_clock(diagnostics) != nullptr && ai_tl_ggs3_clock(diagnostics)->active ? nws_f.wait_until(nws_f_deadline) : nws_f.wait_for(std::chrono::milliseconds(time_limit_nws))) == std::future_status::ready) {
#else
                    if (nws_f.wait_for(std::chrono::milliseconds(time_limit_nws)) == std::future_status::ready) {
#endif
                        std::pair<int, int> nws_result = nws_f.get();
                        nws_value = nws_result.first;
                        nws_move = nws_result.second;
                        nws_success = true;
                    } else {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                        search_cancellation_store(&nws_searching, false);
#else
                        nws_searching = false;
#endif
                        try {
                            (void)nws_f.get();
                        } catch (const std::exception &e) {
                        }
                        if (show_log) {
                            std::cerr << "terminate early cut nws by time limit " << tim() - strt << " ms" << std::endl;
                        }
                    }
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
                    if (nws_success && search_cancellation_load(&nws_searching) && global_searching && nws_value != SCORE_UNDEFINED) {
#else
                    if (nws_success && nws_searching && global_searching && nws_value != SCORE_UNDEFINED) {
#endif
                        report_search_progress(main_depth, SELECTIVITY_PERCENTAGE[early_break_mpc_level], nws_value);
                    }
                    result->nodes += nws_search.n_nodes;
                    result->time = tim() - strt;
                    result->nps = calc_nps(result->nodes, result->time);
                    if (nws_success) {
                        if (nws_value <= nws_alpha) {
                            if (show_log) {
                                std::cerr << "SUCCEEDED second best " << idx_to_coord(nws_move) << " value <= " << nws_value << " time " << tim() - strt << std::endl;
                            }
                            break;
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
                        } else if (search_cancellation_load(&nws_searching)) {
#else
                        } else if (nws_searching) {
#endif
                            if (show_log) {
                                std::cerr << "FAILED second best " << idx_to_coord(nws_move) << " value >= " << nws_value << " time " << tim() - strt << std::endl;
                            }
                        }
                    }
                }
            }
            // check second best move
            /*
            if (!main_is_complete_search && main_depth >= 30 && legal_without_bestmove != 0) {
                Search second_search(&board, main_mpc_level, use_multi_thread, false);
                std::pair<int, int> second_id_result;
                bool second_search_success = false;
                bool second_searching = true;
                uint64_t time_limit_second_search = get_this_search_time_limit(time_limit, tim() - strt);
                std::future<std::pair<int, int>> second_f = std::async(std::launch::async, first_nega_scout_legal, &second_search, alpha, beta, main_depth, main_is_end_search, clogs, legal_without_bestmove, strt, &second_searching);
                if (second_f.wait_for(std::chrono::milliseconds(time_limit_second_search)) == std::future_status::ready) {
                    std::pair<int, int> nws_result = second_f.get();
                    second_search_success = true;
                } else {
                    second_searching = false;
                    second_f.get();
                    if (show_log) {
                        std::cerr << "terminate second search by time limit " << tim() - strt << " ms" << std::endl;
                    }
                }
            }
            */
            policy_changed_before = policy_changed;
        }
        //if (main_depth > 10 && pop_count_ull(board.get_legal()) == 1) { // not use_legal
        //    break; // there is only 1 move
        //}
#if EGAROUCID_EARLY_ENDGAME_SCHEDULE
        const uint64_t elapsed_after_iteration = tim() - strt;
        const bool baseline_would_continue_mid = main_depth <
            max_depth - IDSEARCH_ENDSEARCH_PRESEARCH_OFFSET_TIMELIMIT;
        const AI_TL_Early_Endgame_Decision early_endgame = ai_tl_early_endgame_decision(
            max_depth,
            main_depth,
            (uint_fast8_t)main_mpc_level,
            main_is_end_search,
            search_success,
            elapsed_after_iteration,
            active_time_limit,
            previous_iteration_time,
            previous_iteration_nodes,
            prior_iteration_time,
            prior_iteration_nodes
        );
#if EGAROUCID_TL_PREDICT_FIRST_ENDGAME
        if (search_success && !main_is_end_search && main_mpc_level == MPC_74_LEVEL &&
            main_depth > first_endgame_mid_depth) {
            if (first_endgame_mid_depth > 0 && first_endgame_mid_nodes > 0ULL) {
                const double ratio = (double)main_search.n_nodes / (double)first_endgame_mid_nodes;
                first_endgame_growth = std::clamp(
                    std::pow(ratio, 1.0 / (main_depth - first_endgame_mid_depth)), 1.25, 3.0);
            }
            first_endgame_mid_depth = main_depth;
            first_endgame_mid_msec = previous_iteration_time;
            first_endgame_mid_nodes = main_search.n_nodes;
        }
        bool first_endgame_fits = true;
        if (baseline_would_continue_mid && early_endgame.start && first_endgame_mid_depth > 0) {
            const int extra_depth = std::max(0,
                max_depth - IDSEARCH_ENDSEARCH_PRESEARCH_OFFSET_TIMELIMIT - first_endgame_mid_depth);
            const double predicted_msec = (double)first_endgame_mid_msec *
                std::pow(first_endgame_growth, extra_depth);
            const uint64_t remaining_msec = get_this_search_time_limit(active_time_limit, elapsed_after_iteration);
            first_endgame_fits = predicted_msec <= (double)remaining_msec;
            if (show_log) {
                std::cerr << "first endgame prediction " << predicted_msec
                          << " remaining " << remaining_msec
                          << " mid74-depth " << first_endgame_mid_depth
                          << " growth " << first_endgame_growth
                          << (first_endgame_fits ? " allow" : " continue-mid") << std::endl;
            }
        }
        const bool start_early_endgame = baseline_would_continue_mid && early_endgame.start && first_endgame_fits;
#else
        const bool start_early_endgame = baseline_would_continue_mid && early_endgame.start;
#endif
        if (show_log && start_early_endgame) {
            const uint64_t remaining_msec = get_this_search_time_limit(
                active_time_limit,
                elapsed_after_iteration
            );
            std::cerr << "early endgame switch " << early_endgame.reason
                      << " after mid depth " << main_depth
                      << "@" << SELECTIVITY_PERCENTAGE[main_mpc_level] << "%"
                      << " elapsed " << elapsed_after_iteration
                      << " iteration " << previous_iteration_time
                      << " nodes " << main_search.n_nodes
                      << " growth " << to_fixed2_str(early_endgame.node_growth)
                      << " predicted-next " << early_endgame.predicted_next_mid_msec
                      << " reserve " << early_endgame.endgame_reserve_msec
                      << " remaining " << remaining_msec << std::endl;
        }
        if (baseline_would_continue_mid && !start_early_endgame) { // next: midgame search
#else
        if (main_depth < max_depth - IDSEARCH_ENDSEARCH_PRESEARCH_OFFSET_TIMELIMIT) { // next: midgame search
#endif
            if (main_depth <= 15 && main_depth < max_depth - 3) {
                main_depth += 3;
                if (main_depth > 13 && main_mpc_level == MPC_100_LEVEL) {
                    main_mpc_level = MPC_74_LEVEL;
                }
            } else {
                if (main_depth + 1 < 23) {
                    ++main_depth;
                    if (main_depth > 13 && main_mpc_level == MPC_100_LEVEL) {
                        main_mpc_level = MPC_74_LEVEL;
                    }
                } else {
                    int verify_mpc_level = get_ai_tl_mid_verify_mpc_level(main_depth);
                    if (main_mpc_level < verify_mpc_level) {
                        ++main_mpc_level;
                    } else {
                        ++main_depth;
                        main_mpc_level = MPC_74_LEVEL;
#if EGAROUCID_GGS3_MID_88_FIRST_ENABLED
                        if (max_depth >= 47 && max_depth <= 50 && main_depth >= 32) {
                            main_mpc_level = MPC_88_LEVEL;
                        }
#endif
                    }
                }
            }
        } else { // next: endgame search
//#if IS_GGS_TOURNAMENT
            // if (max_depth >= 43) {
            //     std::cerr << "no endgame search here with " << max_depth << " empties" << std::endl;
            //     break;
            // } else
//#endif
            if (main_depth < max_depth) {
                main_depth = max_depth;
                main_mpc_level = AI_TL_ENDGAME_INITIAL_MPC_LEVEL;
            } else {
                if (main_mpc_level < ai_endgame_max_mpc_level(max_depth)) {
                    main_mpc_level = ai_endgame_next_mpc_level(max_depth, main_mpc_level);
                } else {
                    // if (show_log) {
                    //     std::cerr << "completely searched" << std::endl;
                    // }
                    break;
                }
            }
        }
#if EGAROUCID_GGS3_ROOT_WINNER_RECHECK_ENABLED
        if (recheck_eligible && search_success && !result->is_end_search && result->depth > 0 &&
            global_searching && search_cancellation_load(searching)) {
            const auto &challenger = latest_winner.policy == result->policy ? previous_winner : latest_winner;
            if (is_valid_policy(challenger.policy) && (fallback_legal & (1ULL << challenger.policy)) &&
                challenger.policy != result->policy && challenger.depth >= result->depth - 2) {
                const auto now = std::chrono::steady_clock::now();
                uint64_t remaining = get_this_search_time_limit(active_time_limit, tim() - strt);
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                remaining = ai_tl_ggs3_low_clock_limit(remaining, diagnostics);
#endif
                const double growth = ai_tl_next_iteration_growth(main_search.n_nodes, prior_iteration_nodes,
                                                                  previous_iteration_time, prior_iteration_time);
                uint64_t recheck_msec = std::min<uint64_t>(remaining, EGAROUCID_GGS3_ROOT_WINNER_RECHECK_MSEC);
                bool next_will_not_fit = std::ceil(previous_iteration_time * growth) > remaining;
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
                uint64_t recheck_nodes = UINT64_MAX;
                if (screen) {
                    const uint64_t nodes_left = screen->remaining(result->nodes);
                    next_will_not_fit = std::ceil(main_search.n_nodes * growth) > nodes_left;
                    recheck_nodes = std::min(nodes_left, screen->winner_reserve_nodes);
                    recheck_msec = recheck_nodes ? remaining : 0ULL;
                }
#endif
                if (recheck_msec > 0ULL && next_will_not_fit) {
                    ai_tl_ggs3_recheck_winner(board, clogs, challenger, result, use_multi_thread, thread_id,
                        strt, now + std::chrono::milliseconds(recheck_msec), searching, show_log
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
                        , recheck_nodes
#endif
                    );
                    break;
                }
            }
        }
#endif
#if IS_GGS_TOURNAMENT
        if (
            diagnostics != nullptr &&
            !conditional_match_reserve_released &&
            !diagnostics->reserve_held &&
            tim() - strt >= active_time_limit
        ) {
            const bool hold_reserve = ai_tl_ggs_should_hold_match_reserve(
                diagnostics,
                *result,
                main_depth,
                SELECTIVITY_PERCENTAGE[main_mpc_level]
            );
            if (hold_reserve) {
                diagnostics->reserve_held = true;
                diagnostics->reserved_time_msec = std::min<uint64_t>(
                    conditional_match_reserve,
                    get_this_search_time_limit(time_limit, tim() - strt)
                );
                if (show_log) {
                    std::cerr << "ggs match-boundary reserve held " << diagnostics->reserved_time_msec
                              << " ms oscillation " << diagnostics->policy_oscillation
                              << " next_selectivity_incomplete " << diagnostics->next_selectivity_incomplete
                              << " pair_sum " << diagnostics->pair_value + result->value << std::endl;
                }
                break;
            }
            conditional_match_reserve_released = true;
            active_time_limit = time_limit;
            if (show_log) {
                std::cerr << "ggs match-boundary reserve released " << conditional_match_reserve << " ms" << std::endl;
            }
        }
#endif
    }
#if EGAROUCID_TL_KEEP_MID_UNTIL_88
    if (first_endgame_mid_pending && (!result->is_end_search || result->probability < 88.0)) {
        // Apply the move rule only to the returned result, so the normal
        // verification, TT writes, aspiration and iteration schedule still run.
        const uint64_t nodes = result->nodes;
        const uint64_t elapsed = result->time;
        *result = first_endgame_mid_fallback;
        result->nodes = nodes;
        result->time = elapsed;
        result->nps = calc_nps(nodes, elapsed);
        if (show_log) {
            std::cerr << "first-endgame-74-keep-mid-until-88 policy " << idx_to_coord(result->policy)
                      << " value " << result->value << " depth " << result->depth << std::endl;
        }
    }
#endif
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
    if (show_log && diagnostics != nullptr && diagnostics->enable_e45_step98) {
        std::cerr << "ggs3-e45-step98 n_empties=" << max_depth
                  << " status=" << e45_step98.status << " started=" << e45_step98.started
                  << " clock_ms=" << diagnostics->e45_clock_msec
                  << " completed93=" << e45_step98.observed93
                  << " completed93_ms=" << e45_step98.completed93_msec
                  << " move98=" << idx_to_coord(e45_step98.candidate98.second)
                  << " value98=" << e45_step98.candidate98.first
                  << " move93=" << idx_to_coord(e45_step98.saved93.policy)
                  << " value93=" << e45_step98.saved93.value
                  << " returned=" << idx_to_coord(result->policy) << " value=" << result->value
                  << " probability=" << result->probability
                  << " used_ms=" << tim() - strt << std::endl;
    }
#endif
    if (show_log && result->is_end_search && result->probability == 100) {
        std::cerr << (result->is_exact_lower_bound ? "exact lower bound proved" : "completely searched") << std::endl;
    }
}


/*
    @brief Get a result of a search

    Firstly, if using MPC, execute clog search for finding special endgame.
    Then do some pre-search, and main search.

    @param board                board to solve
    @param depth                depth to search
    @param mpc_level            MPC level
    @param show_log             show log?
    @param use_multi_thread     search in multi thread?
    @return the result in Search_result structure
*/
inline Search_result tree_search_legal(Board board, int alpha, int beta, int depth, uint_fast8_t mpc_level, bool show_log, uint64_t use_legal, bool use_multi_thread, uint64_t time_limit, thread_id_t thread_id, bool *searching, AI_TL_Iteration_Diagnostics *diagnostics = nullptr) {
// EGAROUCID_TT_NO_LEVEL_AGING (diagnostic): fixed-level searches do not age the table either, as the timed search
// (iterative_deepening_search_time_limit, which never calls this function) does not
#if USE_CLUSTERED_TT && !defined(EGAROUCID_TT_NO_LEVEL_AGING)
    transposition_table.reset_importance();
#endif
    //thread_pool.tell_start_using();
    Search_result res;
    depth = std::min(HW2 - board.n_discs(), depth);
    bool is_end_search = (HW2 - board.n_discs() == depth);
    if (is_end_search) {
        mpc_level = ai_endgame_root_mpc_level(depth, mpc_level);
    }
    bool use_time_limit = (time_limit != TIME_LIMIT_INF);
    std::vector<Clog_result> clogs;
    uint64_t clog_nodes = 0;
    uint64_t clog_time = 0;
    if (mpc_level != MPC_100_LEVEL || use_time_limit) {
        uint64_t strt = tim();
        int clog_depth = std::min(depth, CLOG_SEARCH_MAX_DEPTH);
        if (use_time_limit) {
            clog_depth = CLOG_SEARCH_MAX_DEPTH;
        }
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        if (diagnostics != nullptr && diagnostics->low_clock.active) {
            const auto clog_deadline = diagnostics->low_clock.wait_deadline(time_limit);
            const uint64_t clog_budget = ai_tl_ggs3_low_clock_limit(time_limit, diagnostics);
            if (clog_budget > 0ULL && global_searching && search_cancellation_load(searching)) {
                alignas(std::atomic_ref<bool>::required_alignment) bool clog_searching = true;
                const Clog_cancellation_context cancellation{{searching, nullptr}, &clog_deadline};
                auto clog_future = std::async(std::launch::async, first_clog_search,
                    board, &clog_nodes, clog_depth, use_legal, &clog_searching, &cancellation);
                if (clog_future.wait_until(clog_deadline) != std::future_status::ready) {
                    search_cancellation_store(&clog_searching, false);
                }
                // Join before proceeding; cancellation and joining consume the same budget.
                clogs = clog_future.get();
            }
        } else
#endif
        clogs = first_clog_search(board, &clog_nodes, clog_depth, use_legal, searching);
        clog_time = tim() - strt;
        if (show_log) {
            std::cerr << "clog search depth " << clog_depth << " time " << clog_time << " nodes " << clog_nodes << " nps " << calc_nps(clog_nodes, clog_time) << std::endl;
            for (int i = 0; i < (int)clogs.size(); ++i) {
                std::cerr << "clogsearch " << i + 1 << "/" << clogs.size() << " " << idx_to_coord(clogs[i].pos) << " value " << clogs[i].val << std::endl;
            }
        }
        res.clog_nodes = clog_nodes;
        res.clog_time = clog_time;
    }
    if (use_legal) {
        uint64_t time_limit_proc = TIME_LIMIT_INF;
        if (use_time_limit) {
            if (time_limit > clog_time) {
                time_limit_proc = time_limit - clog_time;
            } else {
                time_limit_proc = 1;
            }
        }
        if (use_time_limit) {
            /*
            if (HW2 - board.n_discs() >= 30) {
                uint64_t strt_selfplay = tim();
                uint64_t selfplay_time = time_limit_proc * 0.3;
                time_management_selfplay(board, show_log, use_legal, selfplay_time);
                time_limit_proc -= tim() - strt_selfplay;
            }
            */
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
            time_limit_proc = ai_tl_ggs3_low_clock_limit(time_limit_proc, diagnostics);
#endif
            iterative_deepening_search_time_limit(board, alpha, beta, show_log, clogs, use_legal, use_multi_thread, thread_id, &res, time_limit_proc, searching, diagnostics);
        } else {
            iterative_deepening_search(board, alpha, beta, depth, mpc_level, show_log, clogs, use_legal, use_multi_thread, thread_id, &res, searching);
        }
    }
    // Iterative deepening assigns a complete Search_result, so restore the
    // separately counted preliminary search after that assignment. Keep its
    // time separate: callers timing tree_search_legal already include it.
    res.clog_nodes = clog_nodes;
    res.clog_time = clog_time;
    //thread_pool.tell_finish_using();
    //thread_pool.reset_unavailable();
    //delete_tt(&board, 6);
    return res;
}

/*
    @brief Get a result of a search with book or search

    Firstly, check if the given board is in the book.
    Then search the board and get the result.

    @param board                board to solve
    @param level                level of AI
    @param alpha                search window (alpha)
    @param beta                 search window (beta)
    @param use_book             use book?
	@param book_acc_level		book accuracy level
    @param use_multi_thread     search in multi thread?
    @param show_log             show log?
    @return the result in Search_result structure
*/
Search_result ai_common(Board board, int alpha, int beta, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, uint64_t use_legal, bool use_specified_move_book, uint64_t time_limit, thread_id_t thread_id, bool *searching, AI_TL_Iteration_Diagnostics *diagnostics = nullptr) {
    Search_result res;
    int value_sign = 1;
    if (board.get_legal() == 0ULL) {
        board.pass();
        if (board.get_legal() == 0ULL) {
            res.level = MAX_LEVEL;
            res.policy = 64;
            res.value = -board.score_player();
            res.depth = 0;
            res.nps = 0;
            res.is_end_search = true;
            res.probability = 100;
            return res;
        } else{
            if (show_log) {
                std::cerr << "pass found in ai_common!" << std::endl;
            }
            value_sign = -1;
        }
    }
    int depth;
    bool is_mid_search;
    uint_fast8_t mpc_level;
    get_level(level, board.n_discs() - 4, &is_mid_search, &depth, &mpc_level);
    if (show_log && time_limit == TIME_LIMIT_INF) {
        std::cerr << "level status " << level << " " << board.n_discs() - 4 << " discs depth " << depth << "@" << SELECTIVITY_PERCENTAGE[mpc_level] << "%" << std::endl;
    }
#ifndef NO_BOOK
    Book_value book_result;
    if (use_specified_move_book) {
        book_result = book.get_specified_best_move(&board, use_legal);
    } else{
        book_result = book.get_random(&board, book_acc_level, use_legal);
    }
    if (is_valid_policy(book_result.policy) && use_book) {
        if (show_log) {
            std::cerr << "book found " << value_sign * book_result.value << " " << idx_to_coord(book_result.policy) << std::endl;
        }
        if (book_acc_level == 0) { // accurate book level
            std::vector<Book_value> book_moves = book.get_all_moves_with_value(&board);
            for (const Book_value &move: book_moves) {
                use_legal &= ~(1ULL << move.policy);
            }
            if (use_legal != 0) { // there is moves out of book
                if (show_log) {
                    std::cerr << "there are " << pop_count_ull(use_legal) << " moves out of book" << std::endl;
                }
                int n_alpha = book_result.value;
                Search_result additional_res = tree_search_legal(board, n_alpha, n_alpha + 1, depth, mpc_level, show_log, use_legal, use_multi_thread, time_limit, thread_id, searching, diagnostics);
                if (additional_res.value <= n_alpha) { // no better move found in book
                    res.level = LEVEL_TYPE_BOOK;
                    res.policy = book_result.policy;
                    res.value = value_sign * book_result.value;
                    res.depth = SEARCH_BOOK;
                    res.clog_nodes = additional_res.clog_nodes;
                    res.clog_time = additional_res.clog_time;
                    res.nodes = additional_res.nodes;
                    res.depth = additional_res.depth;
                    res.time = additional_res.time;
                    res.nps = additional_res.nps;
                    res.is_end_search = false;
                    res.probability = additional_res.probability;
                } else {
                    if (show_log) {
                        std::cerr << "there are better move out of book" << std::endl;
                    }
                    res = tree_search_legal(board, n_alpha, beta, depth, mpc_level, show_log, use_legal, use_multi_thread, time_limit, thread_id, searching, diagnostics);
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                    ai_tl_ggs3_keep_book_first_result(&res, additional_res, ai_tl_ggs3_clock(diagnostics), HW2 - board.n_discs(), n_alpha + 1);
#endif
                    res.level = level;
                    res.time += additional_res.time;
                    res.nodes += additional_res.nodes;
                    res.clog_nodes += additional_res.clog_nodes;
                    res.clog_time += additional_res.clog_time;
                    res.nps = calc_nps(res.nodes, res.time);
                }
            } else {
                if (show_log) {
                    std::cerr << "all moves are in book" << std::endl;
                }
                res.level = LEVEL_TYPE_BOOK;
                res.policy = book_result.policy;
                res.value = value_sign * book_result.value;
                res.depth = SEARCH_BOOK;
                res.nps = 0;
                res.is_end_search = false;
                res.probability = 100;
            }
        } else {
            // book accuracy != 0
            res.level = LEVEL_TYPE_BOOK;
            res.policy = book_result.policy;
            res.value = value_sign * book_result.value;
            res.depth = SEARCH_BOOK;
            res.nps = 0;
            res.is_end_search = false;
            res.probability = 100;
        }
    } else
#endif
    {
        res = tree_search_legal(board, alpha, beta, depth, mpc_level, show_log, use_legal, use_multi_thread, time_limit, thread_id, searching, diagnostics);
        res.level = level;
    }
    res.value *= value_sign;
    return res;
}

/*
    @brief Get a result of a search with book or search

    Firstly, check if the given board is in the book.
    Then search the board and get the result.

    @param board                board to solve
    @param level                level of AI
    @param use_book             use book?
	@param book_acc_level		book accuracy level
    @param use_multi_thread     search in multi thread?
    @param show_log             show log?
    @return the result in Search_result structure
*/
Search_result ai(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log) {
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    Search_result forced;
    if (ai_forced_move(board, &forced)) return forced;
#endif
    // std::cerr << "ai " << (HW2 - board.n_discs()) << " empties level " << level << std::endl;
    bool searching = true;
    return ai_common(board, -SCORE_MAX, SCORE_MAX, level, use_book, book_acc_level, use_multi_thread, show_log, board.get_legal(), false, TIME_LIMIT_INF, THREAD_ID_NONE, &searching);
}

Search_result ai_searching(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, bool *searching) {
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    Search_result forced;
    if (ai_forced_move(board, &forced)) return forced;
#endif
    return ai_common(board, -SCORE_MAX, SCORE_MAX, level, use_book, book_acc_level, use_multi_thread, show_log, board.get_legal(), false, TIME_LIMIT_INF, THREAD_ID_NONE, searching);
}

Search_result ai_searching_thread_id(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, thread_id_t thread_id, bool *searching) {
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    Search_result forced;
    if (ai_forced_move(board, &forced)) return forced;
#endif
    return ai_common(board, -SCORE_MAX, SCORE_MAX, level, use_book, book_acc_level, use_multi_thread, show_log, board.get_legal(), false, TIME_LIMIT_INF, thread_id, searching);
}

Search_result ai_legal(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, uint64_t use_legal) {
    bool searching = true;
    return ai_common(board, -SCORE_MAX, SCORE_MAX, level, use_book, book_acc_level, use_multi_thread, show_log, use_legal, false, TIME_LIMIT_INF, THREAD_ID_NONE, &searching);
}

Search_result ai_legal_window(Board board, int alpha, int beta, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, uint64_t use_legal) {
    bool searching = true;
    return ai_common(board, alpha, beta, level, use_book, book_acc_level, use_multi_thread, show_log, use_legal, false, TIME_LIMIT_INF, THREAD_ID_NONE, &searching);
}

Search_result ai_legal_searching(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, uint64_t use_legal, bool *searching) {
    return ai_common(board, -SCORE_MAX, SCORE_MAX, level, use_book, book_acc_level, use_multi_thread, show_log, use_legal, false, TIME_LIMIT_INF, THREAD_ID_NONE, searching);
}

Search_result ai_legal_searching_thread_id(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, uint64_t use_legal, thread_id_t thread_id, bool *searching) {
    return ai_common(board, -SCORE_MAX, SCORE_MAX, level, use_book, book_acc_level, use_multi_thread, show_log, use_legal, false, TIME_LIMIT_INF, thread_id, searching);
}

Search_result ai_window(Board board, int alpha, int beta, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log) {
    bool searching = true;
    return ai_common(board, alpha, beta, level, use_book, book_acc_level, use_multi_thread, show_log, board.get_legal(), false, TIME_LIMIT_INF, THREAD_ID_NONE, &searching);
}

Search_result ai_window_legal(Board board, int alpha, int beta, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, uint64_t use_legal) {
    bool searching = true;
    return ai_common(board, alpha, beta, level, use_book, book_acc_level, use_multi_thread, show_log, use_legal, false, TIME_LIMIT_INF, THREAD_ID_NONE, &searching);
}

Search_result ai_window_legal_searching(Board board, int alpha, int beta, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, uint64_t use_legal, bool *searching) {
    return ai_common(board, alpha, beta, level, use_book, book_acc_level, use_multi_thread, show_log, use_legal, false, TIME_LIMIT_INF, THREAD_ID_NONE, searching);
}

Search_result ai_window_searching(Board board, int alpha, int beta, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, bool *searching) {
    return ai_common(board, alpha, beta, level, use_book, book_acc_level, use_multi_thread, show_log, board.get_legal(), false, TIME_LIMIT_INF, THREAD_ID_NONE, searching);
}

Search_result ai_specified(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log) {
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    Search_result forced;
    if (ai_forced_move(board, &forced)) return forced;
#endif
    bool searching = true;
    return ai_common(board, -SCORE_MAX, SCORE_MAX, level, use_book, book_acc_level, use_multi_thread, show_log, board.get_legal(), true, TIME_LIMIT_INF, THREAD_ID_NONE, &searching);
}

std::vector<Search_result> ai_best_n_moves_searching(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, int n_moves, bool *searching) {
    Search_result best = ai_searching(board, level, true, 0, true, show_log, searching);
    std::vector<Search_result> search_results;
    search_results.emplace_back(best);
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    if (!is_valid_policy(best.policy)) return search_results;
#endif
    int alpha = -SCORE_MAX;
    int beta = best.value;
    uint64_t legal = board.get_legal() ^ (1ULL << best.policy);
    while (legal && search_results.size() < n_moves) {
        Search_result result_loss = ai_window_legal_searching(board, alpha, beta, level, true, 0, true, show_log, legal, searching);
#if EGAROUCID_SKIP_SINGLE_AND_PASS
        if (!is_valid_policy(result_loss.policy)) break;
#endif
        legal ^= 1ULL << result_loss.policy;
        search_results.emplace_back(result_loss);
    }
    return search_results;
}

std::vector<Search_result> ai_best_moves_loss_searching(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, int loss_max, bool *searching) {
    Search_result best = ai_searching(board, level, true, 0, true, show_log, searching);
    std::vector<Search_result> search_results;
    search_results.emplace_back(best);
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    if (!is_valid_policy(best.policy)) return search_results;
#endif
    int alpha = best.value - loss_max - 1;
    int beta = best.value;
    uint64_t legal = board.get_legal() ^ (1ULL << best.policy);
    while (legal && (*searching)) {
        Search_result result_loss = ai_window_legal_searching(board, alpha, beta, level, true, 0, true, show_log, legal, searching);
#if EGAROUCID_SKIP_SINGLE_AND_PASS
        if (!is_valid_policy(result_loss.policy)) break;
#endif
        legal ^= 1ULL << result_loss.policy;
        if (*searching) {
            if (result_loss.value >= best.value - loss_max) {
                search_results.emplace_back(result_loss);
            } else {
                break;
            }
        }
    }
    return search_results;
}

Search_result ai_loss_searching(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, int loss_max, bool *searching) {
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    Search_result forced;
    if (ai_forced_move(board, &forced)) return forced;
#endif
    std::vector<Search_result> search_results = ai_best_moves_loss_searching(board, level, use_book, book_acc_level, use_multi_thread, show_log, loss_max, searching);
    if (show_log){
        std::cerr << "play loss candidate " << search_results.size() << " moves: ";
        for (const Search_result &elem: search_results) {
            std::cerr << idx_to_coord(elem.policy) << "@" << elem.value << " ";
        }
        std::cerr << std::endl;
    }
    return search_results[myrandrange(0, (int)search_results.size())];
}

Search_result ai_loss(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, int loss_max) {
    bool searching = true;
    return ai_loss_searching(board, level, use_book, book_acc_level, use_multi_thread, show_log, loss_max, &searching);
}




struct AI_TL_Elem {
    Board board;
    AI_TL_Elem* parent;
    AI_TL_Elem* children[40] = {nullptr}; // max 40 children
    int n_children;
    int n;
    double v;
    double search_v;
    int last_move;
    bool is_complete_search;
    bool good_moves_already_searched;
    int sgn;

    void reset() {
        parent = nullptr;
        n_children = 0;
        n = 0;
        v = SCORE_UNDEFINED;
        search_v = -SCORE_MAX;
        last_move = MOVE_UNDEFINED;
        is_complete_search = false;
        good_moves_already_searched = false;
        sgn = 1;
    }

    AI_TL_Elem() {
        reset();
    }
};



constexpr int AI_TIME_LIMIT_LEVEL = 21;
constexpr int AI_TIME_LIMIT_LEVEL_ROOT = 25;
constexpr int N_MAX_NODES_AI_TL = 1000000;
constexpr int AI_TIME_LIMIT_EXPAND_THRESHOLD = 4;
constexpr int START_NORMAL_SEARCH_EMPTIES = 38;

struct AI_TL_Array {
    std::mutex mtx;
    AI_TL_Elem ai_time_limit_elems[N_MAX_NODES_AI_TL];
    int n_expanded_nodes;

    AI_TL_Array() {
        n_expanded_nodes = 0;
    }
};

// This array is used only by the time-limit search which is commented out below.
// As a global variable it took about 390 MB (1,000,000 elements * 384 bytes) in every process,
// and all elements were initialized at startup. Define it again when that search is enabled.
// AI_TL_Array ai_tl_array;


// Search_result ai_time_limit(Board board, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, uint64_t remaining_time_msec, thread_id_t thread_id, bool *searching) {
//     uint64_t time_limit = calc_time_limit_ply_MCTS(board, remaining_time_msec, show_log);
//     if (show_log) {
//         std::cerr << "ai_time_limit start! tl " << time_limit << " remaining " << remaining_time_msec << " n_empties " << HW2 - board.n_discs() << " " << board.to_str() << std::endl;
//     }
//     uint64_t strt = tim();
//     int n_empties = HW2 - board.n_discs();
//     Search_result search_result;
//     // if (n_empties <= START_NORMAL_SEARCH_EMPTIES || time_limit < 20000ULL) { // normal search
//         search_result = ai_common(board, -SCORE_MAX, SCORE_MAX, MAX_LEVEL, use_book, book_acc_level, use_multi_thread, show_log, board.get_legal(), false, time_limit, thread_id, searching);
//     // } else {
//     //     AI_TL_Elem *root = nullptr;
//     //     for (int i = 0; i < ai_tl_array.n_expanded_nodes; ++i) {
//     //         if (ai_tl_array.ai_time_limit_elems[i].board == board) {
//     //             root = &ai_tl_array.ai_time_limit_elems[i];
//     //             break;
//     //         }
//     //     }
//     //     if (root == nullptr) {
//     //         ai_tl_array.mtx.lock();
//     //             ai_tl_array.n_expanded_nodes = 0;
//     //             root = &ai_tl_array.ai_time_limit_elems[ai_tl_array.n_expanded_nodes++];
//     //             root->reset();
//     //             root->sgn = 1;
//     //             root->board = board;
//     //         ai_tl_array.mtx.unlock();
//     //     }
//     //     search_result.nodes = 0;
//     //     // Search_result root_search_result = ai_searching_thread_id(board, AI_TIME_LIMIT_LEVEL_ROOT, true, 0, true, false, thread_id, searching);
//     //     // search_result.nodes += root_search_result.nodes;
//     //     // std::cerr << "root " << root_search_result.value << std::endl;
//     //     while (tim() - strt < time_limit && *searching && ai_tl_array.n_expanded_nodes < N_MAX_NODES_AI_TL - 3000) {
//     //         if (root->n_children == 1 && root->good_moves_already_searched && root->n >= 20) {
//     //             break;
//     //         }
//     //         AI_TL_Elem *current_node = root;
//     //         // double sum_loss = 0.0;
//     //         ai_tl_array.mtx.lock();
//     //             while (current_node->n_children) {
//     //                 // if (current_node == root && !current_node->good_moves_already_searched) {
//     //                 //     break;
//     //                 // }
//     //                 double current_node_w = -INF;
//     //                 if (!current_node->good_moves_already_searched) {
//     //                     double min_child_v = INF;
//     //                     for (int i = 0; i < current_node->n_children; ++i) {
//     //                         AI_TL_Elem *child = current_node->children[i];
//     //                         if (-HW2 <= -child->v && -child->v <= HW2) {
//     //                             double vv = -child->v;
//     //                             if (-HW2 <= -child->search_v && -child->search_v <= HW2) {
//     //                                 vv = std::max(vv, -child->search_v);
//     //                             }
//     //                             // std::cerr << -child->v << " " << -child->search_v << std::endl;
//     //                             min_child_v = std::min(min_child_v, vv);
//     //                         }
//     //                     }
//     //                     double v = min_child_v / 64.0;
//     //                     double u = 0.2 * sqrt(current_node->n) / (1 + 0);
//     //                     current_node_w = v + u - myrandom() * 0.15;
//     //                     // break;
//     //                 }
//     //                 double max_w = -INF;
//     //                 double additional_loss = 0.0;
//     //                 AI_TL_Elem *max_node = nullptr;
//     //                 // double max_v = -INF;
//     //                 // for (int i = 0; i < current_node->n_children; ++i) {
//     //                 //     AI_TL_Elem *child = current_node->children[i];
//     //                 //     max_v = std::max(max_v, -child->v);
//     //                 // }
//     //                 for (int i = 0; i < current_node->n_children; ++i) {
//     //                     AI_TL_Elem *child = current_node->children[i];
//     //                     // double loss = max_v - (-child->v);
//     //                     // double v = 1.0 - exp((max_v - (-child->v)) - 4.0);
//     //                     // double v = -std::max(0.0, (max_v - (-child->v)) - 2) / 64.0;
//     //                     double v = -child->v / 64.0;
//     //                     double u = 0.2 * sqrt(current_node->n) / (1 + child->n);
//     //                     // double l = 1.5 * loss / 64.0;
//     //                     // double w = v + u - l;
//     //                     double w = v + u;
//     //                     if (current_node == &ai_tl_array.ai_time_limit_elems[0]) {
//     //                         w += myrandom() * 0.05;
//     //                     }
//     //                     if (w > max_w && !child->is_complete_search) {
//     //                         max_w = w;
//     //                         max_node = child;
//     //                         // additional_loss = loss;
//     //                     }
//     //                 }
//     //                 if (current_node_w >= max_w) {
//     //                     // std::cerr << "current node selected" << std::endl;
//     //                     break;
//     //                 } else if (current_node_w != -INF) {
//     //                     std::cerr << "current node not selected" << std::endl;
//     //                 }
//     //                 current_node = max_node;
//     //                 // sum_loss += additional_loss;
//     //                 // if (myrandom() < 0.5 && !current_node->good_moves_already_searched) {
//     //                 //     break;
//     //                 // }
//     //             }
//     //         ai_tl_array.mtx.unlock();
//     //         if (current_node == nullptr) {
//     //             if (show_log) {
//     //                 std::cerr << "no children found, breaking" << std::endl;
//     //             }
//     //             break;
//     //         }
//     //         // std::cerr << "START current node n_discs " << current_node->board.n_discs() << " " << current_node->board.to_str() << " " << idx_to_coord(current_node->last_move) << " n " << current_node->n << " v " << -current_node->v << " complete_search " << current_node->is_complete_search << std::endl;

//     //         uint64_t legal = current_node->board.get_legal();
//     //         for (int i = 0; i < current_node->n_children; ++i) {
//     //             AI_TL_Elem *child = current_node->children[i];
//     //             legal ^= 1ULL << child->last_move;
//     //         }
//     //         if (legal == 0) {
//     //             current_node->good_moves_already_searched = true;
//     //             continue;
//     //         }
            
//     //         AI_TL_Elem *new_node;
//     //         AI_TL_Elem *selfplay_node = current_node;

//     //         double current_node_max_v = -INF;
//     //         for (int i = 0; i < current_node->n_children; ++i) {
//     //             AI_TL_Elem *child = current_node->children[i];
//     //             current_node_max_v = std::max(current_node_max_v, -child->v);
//     //         }

//     //         Flip flip;
//     //         int level = AI_TIME_LIMIT_LEVEL;
//     //         if (selfplay_node == root) {
//     //             level = AI_TIME_LIMIT_LEVEL_ROOT;
//     //         }
//     //         Search_result next_move_search_result = ai_legal_searching_thread_id(selfplay_node->board, level, true, 0, true, false, legal, thread_id, searching);
//     //         search_result.nodes += next_move_search_result.nodes;
//     //         if (next_move_search_result.value + AI_TIME_LIMIT_EXPAND_THRESHOLD < current_node_max_v && next_move_search_result.value + AI_TIME_LIMIT_EXPAND_THRESHOLD < selfplay_node->search_v) {
//     //             selfplay_node->good_moves_already_searched = true;
//     //             continue;
//     //         }
//     //         selfplay_node->search_v = std::max(selfplay_node->search_v, (double)next_move_search_result.value);
//     //         ai_tl_array.mtx.lock();
//     //             new_node = &ai_tl_array.ai_time_limit_elems[ai_tl_array.n_expanded_nodes++];
//     //             new_node->reset();
//     //             new_node->sgn = selfplay_node->sgn * -1;
//     //             new_node->board = selfplay_node->board.copy();
//     //             calc_flip(&flip, &new_node->board, next_move_search_result.policy);
//     //             new_node->board.move_board(&flip);
//     //             new_node->parent = selfplay_node;
//     //             new_node->last_move = next_move_search_result.policy;
//     //             selfplay_node->children[selfplay_node->n_children++] = new_node;
//     //             selfplay_node = new_node;
//     //         ai_tl_array.mtx.unlock();
//     //         if (show_log) {
//     //             // std::cerr << idx_to_coord(next_move_search_result.policy);
//     //         }

//     //         int score_sgn = -1;
//     //         bool search_failed = false;
//     //         while (*searching) {
//     //             if (selfplay_node->board.get_legal() == 0ULL) {
//     //                 score_sgn *= -1;
//     //                 ai_tl_array.mtx.lock();
//     //                     new_node = &ai_tl_array.ai_time_limit_elems[ai_tl_array.n_expanded_nodes++];
//     //                     new_node->reset();
//     //                     new_node->sgn = selfplay_node->sgn * -1;
//     //                     new_node->board = selfplay_node->board.copy();
//     //                     new_node->board.pass();
//     //                     new_node->parent = selfplay_node;
//     //                     new_node->last_move = MOVE_PASS;
//     //                     new_node->v = SCORE_UNDEFINED;
//     //                     new_node->search_v = SCORE_UNDEFINED;
//     //                     selfplay_node->children[selfplay_node->n_children++] = new_node;
//     //                     selfplay_node = new_node;
//     //                 ai_tl_array.mtx.unlock();
//     //                 if (board.get_legal() == 0ULL) {
//     //                     selfplay_node->v = board.score_player();
//     //                     if (show_log) {
//     //                         // std::cerr << "... result " << score_sgn * selfplay_node->v;
//     //                     }
//     //                     break;
//     //                 }
//     //             }
//     //             if (*searching) {
//     //                 Search_result selfplay_search_result = ai_searching_thread_id(selfplay_node->board, AI_TIME_LIMIT_LEVEL, false, 0, true, false, thread_id, searching);
//     //                 if (*searching && is_valid_policy(selfplay_search_result.policy)) {
//     //                     selfplay_node->search_v = selfplay_search_result.value;
//     //                     if (show_log) {
//     //                         // std::cerr << idx_to_coord(selfplay_search_result.policy);
//     //                     }
//     //                     if (selfplay_node->board.n_discs() >= HW2 - 21) { // complete search with last 21 empties in lv.15- (initial level)
//     //                         if (show_log) {
//     //                             // std::cerr << "... result " << score_sgn * selfplay_search_result.value;
//     //                         }
//     //                         selfplay_node->v = selfplay_search_result.value;
//     //                         break;
//     //                     }
//     //                     calc_flip(&flip, &selfplay_node->board, selfplay_search_result.policy);
//     //                     score_sgn *= -1;
//     //                     ai_tl_array.mtx.lock();
//     //                         new_node = &ai_tl_array.ai_time_limit_elems[ai_tl_array.n_expanded_nodes++];
//     //                         new_node->reset();
//     //                         new_node->sgn = selfplay_node->sgn * -1;
//     //                         new_node->board = selfplay_node->board.copy();
//     //                         new_node->board.move_board(&flip);
//     //                         new_node->parent = selfplay_node;
//     //                         new_node->last_move = selfplay_search_result.policy;
//     //                         selfplay_node->children[selfplay_node->n_children++] = new_node;
//     //                         selfplay_node = new_node;
//     //                     ai_tl_array.mtx.unlock();
//     //                 }
//     //             }
//     //             if (!(*searching)) {
//     //                 if (show_log) {
//     //                     // std::cerr << " terminated";
//     //                 }
//     //                 search_failed = true;
//     //                 break;
//     //             }
//     //         }
//     //         if (show_log) {
//     //             // std::cerr << std::endl;
//     //         }

//     //         // std::cerr << "FINISH current node n_discs " << current_node->board.n_discs() << " " << current_node->board.to_str() << " " << idx_to_coord(current_node->last_move) << " n " << current_node->n << " v " << -current_node->v << " complete_search " << current_node->is_complete_search << std::endl;
//     //         ++selfplay_node->n;
//     //         if (!search_failed) {
//     //             ai_tl_array.mtx.lock();
//     //                 AI_TL_Elem *node = selfplay_node->parent;
//     //                 while (node != nullptr) {
//     //                     // node->v = -INF;
//     //                     double v = -INF;
//     //                     node->is_complete_search = node->good_moves_already_searched;
//     //                     node->n = 0;
//     //                     for (int i = 0; i < node->n_children; ++i) {
//     //                         AI_TL_Elem *child = node->children[i];
//     //                         v = std::max(v, -child->v);
//     //                         node->is_complete_search &= child->is_complete_search;
//     //                         node->n += child->n;
//     //                     }
//     //                     // node->v = 0.9 * v + 0.1 * node->v;
//     //                     node->v = v;
//     //                     // if (-HW2 <= node->v && node->v <= HW2) {
//     //                     //     node->v = 0.9 * v + 0.1 * node->v;
//     //                     // } else {
//     //                     //     node->v = v;
//     //                     // }
//     //                     // std::cerr << "discs " << node->board.n_discs() << " " << node->board.to_str() << " n " << node->n << " v " << node->v << std::endl;
//     //                     node = node->parent;
//     //                 }
//     //             ai_tl_array.mtx.unlock();
//     //         }
//     //         // std::cerr << n_expanded_nodes << " nodes expanded" << std::endl;
//     //         // for (int i = 0; i < n_expanded_nodes; ++i) {
//     //         //     AI_TL_Elem elem = ai_time_limit_elems[i];
//     //         //     std::cerr << "elem n_discs " << elem.board.n_discs() << " " << idx_to_coord(elem.last_move) << " n " << elem.n << " v " << -elem.v << " complete_search " << elem.is_complete_search << std::endl;
//     //         // }
//     //         // std::cerr << std::endl;

//     //         int best_n = -1;
//     //         int best_policy = -1;
//     //         double best_value = -INF;
//     //         int second_best_n = -1;
//     //         int second_policy = -1;
//     //         double second_value = -INF;
//     //         for (int i = 0; i < root->n_children; ++i) {
//     //             AI_TL_Elem *child = root->children[i];
//     //             // if (child->n > best_n || (child->n == best_n && -child->v > best_value)) {
//     //             if (-child->v > best_value || (-child->v == best_value && child->n > best_n)) {
//     //                 second_best_n = best_n;
//     //                 second_policy = best_policy;
//     //                 second_value = best_value;
//     //                 best_n = child->n;
//     //                 best_policy = child->last_move;
//     //                 best_value = -child->v;
//     //             // } else if (child->n > second_best_n) {
//     //             } else if (-child->v > second_value) {
//     //                 second_best_n = child->n;
//     //                 second_policy = child->last_move;
//     //                 second_value = -child->v;
//     //             }
//     //         }
//     //         std::cerr << "expanded " << ai_tl_array.n_expanded_nodes << " root n " << root->n << " n_children " << root->n_children << " best " << idx_to_coord(best_policy) << " " << best_value << " / " << best_n << " second " << idx_to_coord(second_policy) << " " << second_value << " / " << second_best_n << " time " << tim() - strt << std::endl;
//     //         if (best_n > second_best_n * 2 && best_value > second_value && root->n > 40) {
//     //             if (show_log) {
//     //                 std::cerr << "enough searched best_n " << best_n << " second_best_n " << second_best_n << std::endl;
//     //             }
//     //             break;
//     //         }
//     //     }
//     //     std::cerr << "level " << AI_TIME_LIMIT_LEVEL << " " << ai_tl_array.n_expanded_nodes << " nodes expanded in " << tim() - strt << " ms" << std::endl;
//     //     int best_n = -1;
//     //     double best_value = -INF;
//     //     for (int i = 0; i < root->n_children; ++i) {
//     //         AI_TL_Elem *child = root->children[i];
//     //         std::cerr << idx_to_coord(child->last_move) << " " << -child->v << " " << child->n << std::endl;
//     //         // if (child->n > best_n || (child->n == best_n && -child->v > best_value)) {
//     //         if (-child->v > best_value || (-child->v == best_value && child->n > best_n)) {
//     //             best_n = child->n;
//     //             best_value = -child->v;
//     //             search_result.policy = child->last_move;
//     //             search_result.value = -child->v;
//     //         }
//     //     }
//     //     search_result.time = tim() - strt;
//     //     search_result.nps = calc_nps(search_result.nodes, search_result.time);
//     // }
//     if (show_log) {
//         std::cerr << "ai_time_limit selected " << idx_to_coord(search_result.policy) << " value " << search_result.value << " depth " << search_result.depth << "@" << search_result.probability << "%" << " time " << tim() - strt << " " << board.to_str() << std::endl << std::endl;
//     }
//     return search_result;
// }






constexpr uint64_t AI_TL_MAIN_SEARCH_RESERVED_TIME = 1000ULL;
constexpr int AI_TL_PRESEARCH_LEVEL = 21;
constexpr int AI_TL_PRESEARCH_MASK_NWS_VALUE_OFFSET = 2;
constexpr int AI_TL_PRESEARCH_ROOT_MASK_NWS_VALUE_OFFSET = 4;
constexpr int AI_TL_PRESEARCH_MASK_INTERVAL = 4;

struct AI_TL_Presearch_Record {
    Board board;
    int n_visits;
    int previous_policy;
    int previous_value;
};

struct AI_TL_Presearch_Path {
    Board board;
    std::vector<int> line;
};

inline uint64_t get_ai_time_limit_presearch_remaining(uint64_t time_limit, uint64_t strt) {
    if (time_limit == TIME_LIMIT_INF) {
        return TIME_LIMIT_INF;
    }
    uint64_t elapsed = tim() - strt;
    if (elapsed >= time_limit) {
        return 0;
    }
    return time_limit - elapsed;
}

inline bool move_ai_time_limit_presearch_child(Board board, int policy, Board *child, std::vector<int> *child_line) {
    uint64_t legal = board.get_legal();
    if (legal == 0) {
        board.pass();
        legal = board.get_legal();
        if (legal == 0) {
            return false;
        }
        if (child_line != nullptr) {
            child_line->emplace_back(MOVE_NOMOVE);
        }
    }
    if (!is_valid_policy(policy) || (legal & (1ULL << policy)) == 0) {
        return false;
    }
    Flip flip;
    calc_flip(&flip, &board, policy);
    board.move_copy(&flip, child);
    if (child_line != nullptr) {
        child_line->emplace_back(policy);
    }
    return true;
}

inline std::string ai_time_limit_presearch_line_str(const std::vector<int> &line, bool passed) {
    std::string res;
    bool last_pass = false;
    for (int policy: line) {
        if (policy == MOVE_NOMOVE) {
            if (!res.empty()) {
                res += " ";
            }
            res += "pass";
            last_pass = true;
        } else {
            if (last_pass) {
                res += " ";
            }
            res += idx_to_coord(policy);
            last_pass = false;
        }
    }
    if (passed) {
        if (!res.empty()) {
            res += " ";
        }
        res += "pass";
    }
    if (res.empty()) {
        res = "root";
    }
    return res;
}

inline void print_ai_time_limit_presearch_result(const std::vector<int> &line, bool passed, const Search_result &result, uint64_t elapsed, bool succeeded) {
    std::cerr << "ai_time_limit presearch line " << ai_time_limit_presearch_line_str(line, passed);
    if (succeeded) {
        std::cerr << " result " << idx_to_coord(result.policy)
                  << " value " << result.value
                  << " depth " << result.depth << "@" << result.probability << "%"
                  << " time " << elapsed << " ms"
                  << " nodes " << result.nodes
                  << std::endl;
    } else {
        std::cerr << " result failed"
                  << " time " << elapsed << " ms"
                  << std::endl;
    }
}

inline void print_ai_time_limit_presearch_root_result(const Search_result &result, bool succeeded, bool used_mask_search) {
    std::cerr << "root ";
    if (succeeded) {
        std::cerr << idx_to_coord(result.policy) << " " << result.value;
        if (used_mask_search) {
            std::cerr << " (masked)";
        }
    } else {
        std::cerr << "failed";
    }
    std::cerr << std::endl;
}

inline int ai_time_limit_presearch_find_record(const Board &board, const std::vector<AI_TL_Presearch_Record> &searched_boards) {
    for (int i = 0; i < (int)searched_boards.size(); ++i) {
        if (searched_boards[i].board == board) {
            return i;
        }
    }
    return -1;
}

inline bool ai_time_limit_presearch_search(Board board, int alpha, int beta, uint64_t use_legal, bool use_multi_thread, uint64_t time_limit, uint64_t strt, thread_id_t thread_id, bool *searching, Search_result *result) {
    uint64_t remaining = get_ai_time_limit_presearch_remaining(time_limit, strt);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    if (remaining == 0 || !global_searching || !(search_cancellation_load(searching))) {
#else
    if (remaining == 0 || !global_searching || !(*searching)) {
#endif
        return false;
    }
    bool search_finished = false;
    if (time_limit == TIME_LIMIT_INF) {
        *result = ai_common(board, alpha, beta, AI_TL_PRESEARCH_LEVEL, false, 0, use_multi_thread, false, use_legal, false, TIME_LIMIT_INF, thread_id, searching);
        search_finished = true;
    } else {
        bool presearch_searching = true;
        std::future<Search_result> search_future = std::async(std::launch::async, ai_common, board, alpha, beta, AI_TL_PRESEARCH_LEVEL, false, 0, use_multi_thread, false, use_legal, false, TIME_LIMIT_INF, thread_id, &presearch_searching, nullptr);
        if (search_future.wait_for(std::chrono::milliseconds(remaining)) == std::future_status::ready) {
            *result = search_future.get();
            search_finished = true;
        } else {
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
            search_cancellation_store(&presearch_searching, false);
#else
            presearch_searching = false;
#endif
            try {
                *result = search_future.get();
            } catch (const std::exception &e) {
            }
        }
    }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    return search_finished && global_searching && search_cancellation_load(searching) && is_valid_policy(result->policy) && (use_legal & (1ULL << result->policy));
#else
    return search_finished && global_searching && *searching && is_valid_policy(result->policy) && (use_legal & (1ULL << result->policy));
#endif
}

inline Search_result ai_time_limit_presearch_raw_search_body(Board board, int alpha, int beta, uint64_t use_legal, bool use_multi_thread, thread_id_t thread_id, bool *searching) {
    uint64_t strt = tim();
    Search_result result;
    bool is_mid_search;
    int depth;
    uint_fast8_t mpc_level;
    get_level(AI_TL_PRESEARCH_LEVEL, board.n_discs() - 4, &is_mid_search, &depth, &mpc_level);
    int max_depth = HW2 - board.n_discs();
    depth = std::min(depth, max_depth);
    bool is_end_search = (depth == max_depth);
    if (is_end_search) {
        mpc_level = std::min(mpc_level, ai_endgame_max_mpc_level(max_depth));
    }
    Search search(&board, mpc_level, use_multi_thread, false);
    search.thread_id = thread_id;
    std::pair<int, int> raw_result = first_nega_scout_legal(&search, alpha, beta, depth, is_end_search, std::vector<Clog_result>(), use_legal, strt, searching);
    result.level = AI_TL_PRESEARCH_LEVEL;
    result.policy = raw_result.second;
    result.value = raw_result.first;
    result.depth = depth;
    result.nodes = search.n_nodes;
    result.time = tim() - strt;
    result.nps = calc_nps(result.nodes, result.time);
    result.is_end_search = is_end_search;
    result.probability = SELECTIVITY_PERCENTAGE[mpc_level];
    return result;
}

inline bool ai_time_limit_presearch_raw_search(Board board, int alpha, int beta, uint64_t use_legal, bool use_multi_thread, uint64_t time_limit, uint64_t strt, thread_id_t thread_id, bool *searching, Search_result *result) {
    uint64_t remaining = get_ai_time_limit_presearch_remaining(time_limit, strt);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    if (remaining == 0 || !global_searching || !(search_cancellation_load(searching))) {
#else
    if (remaining == 0 || !global_searching || !(*searching)) {
#endif
        return false;
    }
    bool search_finished = false;
    if (time_limit == TIME_LIMIT_INF) {
        *result = ai_time_limit_presearch_raw_search_body(board, alpha, beta, use_legal, use_multi_thread, thread_id, searching);
        search_finished = true;
    } else {
        bool presearch_searching = true;
        std::future<Search_result> search_future = std::async(std::launch::async, ai_time_limit_presearch_raw_search_body, board, alpha, beta, use_legal, use_multi_thread, thread_id, &presearch_searching);
        if (search_future.wait_for(std::chrono::milliseconds(remaining)) == std::future_status::ready) {
            *result = search_future.get();
            search_finished = true;
        } else {
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
            search_cancellation_store(&presearch_searching, false);
#else
            presearch_searching = false;
#endif
            try {
                *result = search_future.get();
            } catch (const std::exception &e) {
            }
        }
    }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    return search_finished && global_searching && search_cancellation_load(searching) && is_valid_policy(result->policy) && (use_legal & (1ULL << result->policy));
#else
    return search_finished && global_searching && *searching && is_valid_policy(result->policy) && (use_legal & (1ULL << result->policy));
#endif
}

inline bool ai_time_limit_presearch_once(Board board, const std::vector<int> &line, bool use_multi_thread, uint64_t time_limit, uint64_t strt, thread_id_t thread_id, bool *searching, Search_result *result, std::vector<AI_TL_Presearch_Record> *searched_boards, bool *already_searched, bool *passed, bool allow_mask_search, bool *used_mask_search, bool delete_tt_before_search) {
    uint64_t remaining = get_ai_time_limit_presearch_remaining(time_limit, strt);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    if (remaining == 0 || !global_searching || !(search_cancellation_load(searching))) {
#else
    if (remaining == 0 || !global_searching || !(*searching)) {
#endif
        return false;
    }
    uint64_t legal = board.get_legal();
    *passed = false;
    if (legal == 0) {
        board.pass();
        *passed = true;
        legal = board.get_legal();
        if (legal == 0) {
            return false;
        }
    }
    int record_idx = ai_time_limit_presearch_find_record(board, *searched_boards);
    *already_searched = record_idx != -1;
    *used_mask_search = false;
    if (delete_tt_before_search) {
        transposition_table.del(&board, board.hash());
    }
    bool succeeded = false;
    bool should_not_fallback_to_normal_search = false;
    if (
        allow_mask_search && 
        record_idx != -1 && 
        searched_boards->at(record_idx).n_visits > 0 && 
        searched_boards->at(record_idx).n_visits % AI_TL_PRESEARCH_MASK_INTERVAL == AI_TL_PRESEARCH_MASK_INTERVAL - 1 && 
        is_valid_policy(searched_boards->at(record_idx).previous_policy) && 
        is_valid_score(searched_boards->at(record_idx).previous_value)
    ) {
        uint64_t legal_without_previous_best = legal & ~(1ULL << searched_boards->at(record_idx).previous_policy);
        if (legal_without_previous_best != 0) {
            int previous_value = searched_boards->at(record_idx).previous_value;
            Search_result nws_result;
            int nws_value_offset = line.empty() ? AI_TL_PRESEARCH_ROOT_MASK_NWS_VALUE_OFFSET : AI_TL_PRESEARCH_MASK_NWS_VALUE_OFFSET;
            int nws_beta = previous_value - nws_value_offset;
            int nws_alpha = std::max(-SCORE_MAX, nws_beta - 1);
            bool nws_succeeded = ai_time_limit_presearch_raw_search(board, nws_alpha, nws_beta, legal_without_previous_best, use_multi_thread, time_limit, strt, thread_id, searching, &nws_result);
            if (!nws_succeeded) {
                return false;
            }
            if (nws_result.value >= nws_beta) {
                Search_result masked_result;
                bool masked_succeeded = ai_time_limit_presearch_raw_search(board, previous_value, SCORE_MAX, legal_without_previous_best, use_multi_thread, time_limit, strt, thread_id, searching, &masked_result);
                if (!masked_succeeded) {
                    return false;
                }
                if (masked_result.value == previous_value) {
                    Search_result exact_masked_result;
                    bool exact_masked_succeeded = ai_time_limit_presearch_raw_search(board, -SCORE_MAX, SCORE_MAX, legal_without_previous_best, use_multi_thread, time_limit, strt, thread_id, searching, &exact_masked_result);
                    if (!exact_masked_succeeded) {
                        return false;
                    }
                    masked_result = exact_masked_result;
                }
                if (masked_result.value >= previous_value) {
                    *result = masked_result;
                    succeeded = true;
                    *used_mask_search = true;
                    should_not_fallback_to_normal_search = true;
                } else {
                    succeeded = ai_time_limit_presearch_search(board, -SCORE_MAX, SCORE_MAX, legal, use_multi_thread, time_limit, strt, thread_id, searching, result);
                }
            } else {
                succeeded = ai_time_limit_presearch_search(board, -SCORE_MAX, SCORE_MAX, legal, use_multi_thread, time_limit, strt, thread_id, searching, result);
            }
        }
    }
    if (!succeeded && should_not_fallback_to_normal_search) {
        return false;
    }
    if (!succeeded) {
        succeeded = ai_time_limit_presearch_search(board, -SCORE_MAX, SCORE_MAX, legal, use_multi_thread, time_limit, strt, thread_id, searching, result);
    }
    if (succeeded) {
        if (record_idx == -1) {
            searched_boards->push_back(AI_TL_Presearch_Record{board, 1, result->policy, result->value});
        } else {
            ++searched_boards->at(record_idx).n_visits;
            searched_boards->at(record_idx).previous_policy = result->policy;
            searched_boards->at(record_idx).previous_value = result->value;
        }
    }
    return succeeded;
}

inline bool ai_time_limit_presearch(Board board, bool use_multi_thread, bool show_log, uint64_t time_limit, thread_id_t thread_id, bool *searching, Search_result *last_unmasked_root_result) {
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    if (pop_count_ull(board.get_legal()) <= 1) return false;
#endif
    uint64_t strt = tim();
    int n_loop = 0;
    if (show_log) {
        std::cerr << "ai_time_limit presearch tl " << time_limit << " level " << AI_TL_PRESEARCH_LEVEL << std::endl;
    }
    std::vector<AI_TL_Presearch_Record> searched_boards;
    std::vector<AI_TL_Presearch_Path> path;
    path.push_back(AI_TL_Presearch_Path{board, std::vector<int>()});
    bool going_down = true;
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    while (get_ai_time_limit_presearch_remaining(time_limit, strt) > 0 && global_searching && search_cancellation_load(searching)) {
#else
    while (get_ai_time_limit_presearch_remaining(time_limit, strt) > 0 && global_searching && *searching) {
#endif
        Search_result result;
        bool already_searched = false;
        bool passed = false;
        bool used_mask_search = false;
        uint64_t strt_search = tim();
        bool succeeded = ai_time_limit_presearch_once(path.back().board, path.back().line, use_multi_thread, time_limit, strt, thread_id, searching, &result, &searched_boards, &already_searched, &passed, going_down, &used_mask_search, !going_down);
        bool is_root_search = path.back().line.empty();
        if (show_log && is_root_search) {
            print_ai_time_limit_presearch_root_result(result, succeeded, used_mask_search);
        }
        if (!succeeded) {
            if (show_log && going_down && !is_root_search) {
                print_ai_time_limit_presearch_result(path.back().line, passed, result, tim() - strt_search, false);
            }
            break;
        }
        if (path.back().line.empty() && !passed && !used_mask_search) {
            *last_unmasked_root_result = result;
        }
        if (going_down) {
            if (already_searched) {
                AI_TL_Presearch_Path child = path.back();
                if (!move_ai_time_limit_presearch_child(path.back().board, result.policy, &child.board, &child.line)) {
                    if (show_log && !is_root_search) {
                        print_ai_time_limit_presearch_result(path.back().line, passed, result, tim() - strt_search, true);
                    }
                    break;
                }
                path.push_back(child);
            } else if (path.size() > 1) {
                if (show_log) {
                    print_ai_time_limit_presearch_result(path.back().line, passed, result, tim() - strt_search, true);
                }
                path.pop_back();
                going_down = false;
            } else if (show_log && !is_root_search) {
                print_ai_time_limit_presearch_result(path.back().line, passed, result, tim() - strt_search, true);
            }
        } else {
            if (path.size() > 1) {
                path.pop_back();
            } else {
                going_down = true;
            }
        }
        ++n_loop;
    }
    if (show_log) {
        std::cerr << "ai_time_limit presearch finished loops " << n_loop << " time " << tim() - strt << " ms" << std::endl;
    }
    return is_valid_policy(last_unmasked_root_result->policy);
}

#if IS_GGS_TOURNAMENT
constexpr int AI_TL_GGS_AMBIGUITY_MIN_N_EMPTY = 29;
constexpr int AI_TL_GGS_AMBIGUITY_MAX_N_EMPTY = 50;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_MIN_TIME_LIMIT = 1800ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_MIN_REMAINING_TIME = 25000ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_PROBE_MIN_TIME = 220ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_PROBE_MAX_TIME = 1600ULL;
constexpr double AI_TL_GGS_AMBIGUITY_PROBE_TIME_COE = 0.18;
constexpr double AI_TL_GGS_AMBIGUITY_CLOSE_VALUE = AI_TL_ADDITIONAL_SEARCH_THRESHOLD * 2.0;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_BASE_BONUS = 2500ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_BONUS_PER_CLOSE_MOVE = 4200ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_BONUS_PER_SHALLOW_CLOSE_MOVE = 1600ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_TINY_GAP_BONUS = 3500ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_NARROW_GAP_BONUS = 5500ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_MAX_BONUS = 36000ULL;
constexpr double AI_TL_GGS_AMBIGUITY_MAX_BONUS_COE = 2.20;
constexpr double AI_TL_GGS_AMBIGUITY_NARROW_BEST_ABS_VALUE = 3.0;
constexpr double AI_TL_GGS_AMBIGUITY_NARROW_SECOND_GAP = 5.0;
constexpr double AI_TL_GGS_AMBIGUITY_NARROW_GAP_BONUS_COE = 0.65;
constexpr double AI_TL_GGS_AMBIGUITY_DEFENSIVE_BEST_MIN = -10.0;
constexpr double AI_TL_GGS_AMBIGUITY_DEFENSIVE_BEST_MAX = -3.0;
constexpr double AI_TL_GGS_AMBIGUITY_DEFENSIVE_SECOND_GAP = 6.0;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_DEFENSIVE_BASE_BONUS = 3500ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_DEFENSIVE_MAX_BONUS = 8500ULL;
constexpr double AI_TL_GGS_AMBIGUITY_DEFENSIVE_MAX_BONUS_COE = 0.80;
constexpr double AI_TL_GGS_AMBIGUITY_DEEP_BAD_BEST_MIN = -18.0;
constexpr double AI_TL_GGS_AMBIGUITY_DEEP_BAD_BEST_MAX = -10.0;
constexpr double AI_TL_GGS_AMBIGUITY_DEEP_BAD_SECOND_GAP = 5.0;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_DEEP_BAD_BASE_BONUS = 1800ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_DEEP_BAD_MAX_BONUS = 4800ULL;
constexpr double AI_TL_GGS_AMBIGUITY_DEEP_BAD_MAX_BONUS_COE = 0.35;
constexpr int AI_TL_GGS_AMBIGUITY_MIN_RELIABLE_DEPTH = 20;
constexpr int AI_TL_GGS_AMBIGUITY_DEPTH_LAG_TOLERANCE = 8;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_UNRELIABLE_BASE_BONUS = 3000ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_UNRELIABLE_BONUS_PER_CLOSE_MOVE = 2600ULL;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_UNRELIABLE_MAX_BONUS = 22000ULL;
constexpr double AI_TL_GGS_AMBIGUITY_UNRELIABLE_MAX_BONUS_COE = 2.20;
constexpr int AI_TL_GGS_AMBIGUITY_EARLY_CAP_MIN_N_EMPTY = 49;
constexpr uint64_t AI_TL_GGS_AMBIGUITY_EARLY_MAX_BONUS = 6000ULL;
constexpr int AI_TL_GGS_END_BOUNDARY_RESERVE_MIN_N_EMPTY = 34;
constexpr int AI_TL_GGS_END_BOUNDARY_RESERVE_MAX_N_EMPTY = 38;
constexpr double AI_TL_GGS_END_BOUNDARY_RESERVE_CLOSE_VALUE = 3.0;
constexpr double AI_TL_GGS_END_BOUNDARY_RESERVE_RAMP_START_REMAINING = 22000.0;
constexpr double AI_TL_GGS_END_BOUNDARY_RESERVE_FULL_REMAINING = 40000.0;
constexpr double AI_TL_GGS_END_BOUNDARY_RESERVE_LEAVE_MSEC = 12000.0;
constexpr double AI_TL_GGS_END_BOUNDARY_RESERVE_MAX_TIME = 14000.0;

inline uint64_t ai_time_limit_ggs_cap_early_ambiguity_time(const Board &board, uint64_t time_limit, uint64_t boosted_time_limit) {
    const int n_empties = HW2 - board.n_discs();
    if (n_empties >= AI_TL_GGS_AMBIGUITY_EARLY_CAP_MIN_N_EMPTY) {
        return std::min<uint64_t>(boosted_time_limit, time_limit + AI_TL_GGS_AMBIGUITY_EARLY_MAX_BONUS);
    }
    return boosted_time_limit;
}

inline uint64_t ai_time_limit_ggs_end_boundary_reserve_time(
    int n_empties,
    bool ambiguous,
    uint64_t time_limit,
    uint64_t remaining_time_msec
) {
    if (
        !ambiguous ||
        n_empties < AI_TL_GGS_END_BOUNDARY_RESERVE_MIN_N_EMPTY ||
        n_empties > AI_TL_GGS_END_BOUNDARY_RESERVE_MAX_N_EMPTY
    ) {
        return time_limit;
    }
    return time_management_ggs_ramped_endgame_force_time(
        time_limit,
        remaining_time_msec,
        AI_TL_GGS_END_BOUNDARY_RESERVE_RAMP_START_REMAINING,
        AI_TL_GGS_END_BOUNDARY_RESERVE_FULL_REMAINING,
        AI_TL_GGS_END_BOUNDARY_RESERVE_LEAVE_MSEC,
        AI_TL_GGS_END_BOUNDARY_RESERVE_MAX_TIME
    );
}

inline bool ai_time_limit_ggs_end_boundary_is_ambiguous(const std::vector<Ponder_elem> &move_list) {
    double best_value = -INF;
    for (const Ponder_elem &elem: move_list) {
        if (elem.count > 0) {
            best_value = std::max(best_value, elem.value);
        }
    }
    if (best_value <= -INF) {
        return false;
    }
    int close_moves = 0;
    for (const Ponder_elem &elem: move_list) {
        if (elem.count > 0 && elem.value >= best_value - AI_TL_GGS_END_BOUNDARY_RESERVE_CLOSE_VALUE) {
            if (++close_moves >= 2) {
                return true;
            }
        }
    }
    return false;
}

inline uint64_t ai_time_limit_ggs_apply_capped_ambiguity_boost(
    const Board &board,
    uint64_t time_limit,
    uint64_t requested_time_limit,
    uint64_t remaining_time_msec,
    double remaining_moves
) {
    const uint64_t capped = time_management_ggs_cap_time_limit(
        requested_time_limit,
        remaining_time_msec,
        remaining_moves
    );
    return std::max<uint64_t>(
        time_limit,
        ai_time_limit_ggs_cap_early_ambiguity_time(board, time_limit, capped)
    );
}

inline uint64_t ai_time_limit_ggs_ambiguity_probe_time(const Board &board, uint64_t time_limit, uint64_t remaining_time_msec) {
    const int n_empties = HW2 - board.n_discs();
    if (n_empties < AI_TL_GGS_AMBIGUITY_MIN_N_EMPTY || n_empties > AI_TL_GGS_AMBIGUITY_MAX_N_EMPTY) {
        return 0ULL;
    }
    if (time_limit < AI_TL_GGS_AMBIGUITY_MIN_TIME_LIMIT || remaining_time_msec < AI_TL_GGS_AMBIGUITY_MIN_REMAINING_TIME) {
        return 0ULL;
    }
    if (pop_count_ull(board.get_legal()) < 2) {
        return 0ULL;
    }
    uint64_t probe_time = (uint64_t)((double)time_limit * AI_TL_GGS_AMBIGUITY_PROBE_TIME_COE);
    probe_time = std::min<uint64_t>(probe_time, AI_TL_GGS_AMBIGUITY_PROBE_MAX_TIME);
    probe_time = std::min<uint64_t>(probe_time, remaining_time_msec / 40ULL);
    if (probe_time < AI_TL_GGS_AMBIGUITY_PROBE_MIN_TIME) {
        return 0ULL;
    }
    return probe_time;
}

inline uint64_t ai_time_limit_ggs_ambiguity_boost(const Board &board, const std::vector<Ponder_elem> &move_list, uint64_t time_limit, uint64_t remaining_time_msec, bool show_log) {
    double best_value = -INF;
    double second_value = -INF;
    int best_depth = 0;
    int valid_moves = 0;
    for (const Ponder_elem &elem: move_list) {
        if (elem.count <= 0) {
            continue;
        }
        ++valid_moves;
        if (elem.value > best_value) {
            second_value = best_value;
            best_value = elem.value;
            best_depth = elem.depth;
        } else if (elem.value > second_value) {
            second_value = elem.value;
        }
    }
    if (valid_moves < 2) {
        if (show_log) {
            std::cerr << "ggs ambiguity skip valid_moves " << valid_moves << std::endl;
        }
        return time_limit;
    }

    int close_moves = 0;
    int reliable_close_moves = 0;
    std::ostringstream close_move_str;
    for (const Ponder_elem &elem: move_list) {
        if (elem.count <= 0 || elem.value < best_value - AI_TL_GGS_AMBIGUITY_CLOSE_VALUE) {
            continue;
        }
        ++close_moves;
        const bool reliable = elem.depth >= AI_TL_GGS_AMBIGUITY_MIN_RELIABLE_DEPTH && elem.depth + AI_TL_GGS_AMBIGUITY_DEPTH_LAG_TOLERANCE >= best_depth;
        if (reliable) {
            ++reliable_close_moves;
        }
        if (show_log) {
            close_move_str << " " << idx_to_coord(elem.flip.pos) << "(" << std::fixed << std::setprecision(2) << elem.value << ")";
            if (!reliable) {
                close_move_str << "?d" << elem.depth;
            }
        }
    }
    if (close_moves < 2) {
        const double second_gap = best_value - second_value;
        if (
            AI_TL_GGS_AMBIGUITY_DEFENSIVE_BEST_MIN <= best_value &&
            best_value <= AI_TL_GGS_AMBIGUITY_DEFENSIVE_BEST_MAX &&
            second_gap <= AI_TL_GGS_AMBIGUITY_DEFENSIVE_SECOND_GAP
        ) {
            const double gap_ratio = std::max(0.0, std::min(1.0, (AI_TL_GGS_AMBIGUITY_DEFENSIVE_SECOND_GAP - second_gap) / AI_TL_GGS_AMBIGUITY_DEFENSIVE_SECOND_GAP));
            uint64_t bonus = AI_TL_GGS_AMBIGUITY_DEFENSIVE_BASE_BONUS +
                             (uint64_t)((double)(AI_TL_GGS_AMBIGUITY_DEFENSIVE_MAX_BONUS - AI_TL_GGS_AMBIGUITY_DEFENSIVE_BASE_BONUS) * gap_ratio);
            bonus = std::min<uint64_t>(bonus, AI_TL_GGS_AMBIGUITY_DEFENSIVE_MAX_BONUS);
            bonus = std::min<uint64_t>(bonus, (uint64_t)((double)time_limit * AI_TL_GGS_AMBIGUITY_DEFENSIVE_MAX_BONUS_COE));
            const int n_empties = HW2 - board.n_discs();
            const double remaining_moves = (double)(n_empties + 1) / 2.0;
            const uint64_t boosted_time_limit = ai_time_limit_ggs_apply_capped_ambiguity_boost(
                board,
                time_limit,
                time_limit + bonus,
                remaining_time_msec,
                remaining_moves
            );
            if (show_log) {
                std::cerr << "ggs ambiguity defensive best " << best_value
                          << " second_gap " << second_gap
                          << " bonus " << bonus
                          << " tl " << time_limit << " -> " << boosted_time_limit << std::endl;
            }
            return boosted_time_limit;
        }
        if (
            AI_TL_GGS_AMBIGUITY_DEEP_BAD_BEST_MIN <= best_value &&
            best_value < AI_TL_GGS_AMBIGUITY_DEEP_BAD_BEST_MAX &&
            second_gap <= AI_TL_GGS_AMBIGUITY_DEEP_BAD_SECOND_GAP
        ) {
            const double gap_ratio = std::max(0.0, std::min(1.0, (AI_TL_GGS_AMBIGUITY_DEEP_BAD_SECOND_GAP - second_gap) / AI_TL_GGS_AMBIGUITY_DEEP_BAD_SECOND_GAP));
            uint64_t bonus = AI_TL_GGS_AMBIGUITY_DEEP_BAD_BASE_BONUS +
                             (uint64_t)((double)(AI_TL_GGS_AMBIGUITY_DEEP_BAD_MAX_BONUS - AI_TL_GGS_AMBIGUITY_DEEP_BAD_BASE_BONUS) * gap_ratio);
            bonus = std::min<uint64_t>(bonus, AI_TL_GGS_AMBIGUITY_DEEP_BAD_MAX_BONUS);
            bonus = std::min<uint64_t>(bonus, (uint64_t)((double)time_limit * AI_TL_GGS_AMBIGUITY_DEEP_BAD_MAX_BONUS_COE));
            const int n_empties = HW2 - board.n_discs();
            const double remaining_moves = (double)(n_empties + 1) / 2.0;
            const uint64_t boosted_time_limit = ai_time_limit_ggs_apply_capped_ambiguity_boost(
                board,
                time_limit,
                time_limit + bonus,
                remaining_time_msec,
                remaining_moves
            );
            if (show_log) {
                std::cerr << "ggs ambiguity deep-bad best " << best_value
                          << " second_gap " << second_gap
                          << " bonus " << bonus
                          << " tl " << time_limit << " -> " << boosted_time_limit << std::endl;
            }
            return boosted_time_limit;
        }
        if (
            -AI_TL_GGS_AMBIGUITY_NARROW_BEST_ABS_VALUE <= best_value &&
            best_value <= AI_TL_GGS_AMBIGUITY_NARROW_BEST_ABS_VALUE &&
            second_gap <= AI_TL_GGS_AMBIGUITY_NARROW_SECOND_GAP
        ) {
            uint64_t bonus = std::min<uint64_t>(
                AI_TL_GGS_AMBIGUITY_NARROW_GAP_BONUS,
                (uint64_t)((double)time_limit * AI_TL_GGS_AMBIGUITY_NARROW_GAP_BONUS_COE)
            );
            const int n_empties = HW2 - board.n_discs();
            const double remaining_moves = (double)(n_empties + 1) / 2.0;
            const uint64_t boosted_time_limit = ai_time_limit_ggs_apply_capped_ambiguity_boost(
                board,
                time_limit,
                time_limit + bonus,
                remaining_time_msec,
                remaining_moves
            );
            if (show_log) {
                std::cerr << "ggs ambiguity narrow best " << best_value
                          << " second_gap " << second_gap
                          << " bonus " << bonus
                          << " tl " << time_limit << " -> " << boosted_time_limit << std::endl;
            }
            return boosted_time_limit;
        }
        if (show_log) {
            std::cerr << "ggs ambiguity quiet best " << best_value << " second_gap " << second_gap << std::endl;
        }
        return time_limit;
    }
    if (reliable_close_moves < 2) {
        uint64_t bonus = AI_TL_GGS_AMBIGUITY_UNRELIABLE_BASE_BONUS +
                         AI_TL_GGS_AMBIGUITY_UNRELIABLE_BONUS_PER_CLOSE_MOVE * (uint64_t)(close_moves - 1);
        const double second_gap = best_value - second_value;
        bonus = std::min<uint64_t>(bonus, AI_TL_GGS_AMBIGUITY_UNRELIABLE_MAX_BONUS);
        bonus = std::min<uint64_t>(bonus, (uint64_t)((double)time_limit * AI_TL_GGS_AMBIGUITY_UNRELIABLE_MAX_BONUS_COE));

        const int n_empties = HW2 - board.n_discs();
        const double remaining_moves = (double)(n_empties + 1) / 2.0;
        const uint64_t boosted_time_limit = ai_time_limit_ggs_apply_capped_ambiguity_boost(
            board,
            time_limit,
            time_limit + bonus,
            remaining_time_msec,
            remaining_moves
        );
        if (show_log) {
            std::cerr << "ggs ambiguity unreliable close_moves " << close_moves << "/" << valid_moves
                      << " reliable " << reliable_close_moves
                      << " best_depth " << best_depth
                      << " second_gap " << second_gap
                      << " bonus " << bonus
                      << " tl " << time_limit << " -> " << boosted_time_limit
                      << " moves" << close_move_str.str() << std::endl;
        }
        return boosted_time_limit;
    }

    uint64_t bonus = AI_TL_GGS_AMBIGUITY_BASE_BONUS +
                     AI_TL_GGS_AMBIGUITY_BONUS_PER_CLOSE_MOVE * (uint64_t)(reliable_close_moves - 1);
    if (close_moves > reliable_close_moves) {
        bonus += AI_TL_GGS_AMBIGUITY_BONUS_PER_SHALLOW_CLOSE_MOVE * (uint64_t)(close_moves - reliable_close_moves);
    }
    const double second_gap = best_value - second_value;
    if (second_gap <= AI_TL_ADDITIONAL_SEARCH_THRESHOLD) {
        bonus += AI_TL_GGS_AMBIGUITY_TINY_GAP_BONUS;
    }
    bonus = std::min<uint64_t>(bonus, AI_TL_GGS_AMBIGUITY_MAX_BONUS);
    bonus = std::min<uint64_t>(bonus, (uint64_t)((double)time_limit * AI_TL_GGS_AMBIGUITY_MAX_BONUS_COE));

    const int n_empties = HW2 - board.n_discs();
    const double remaining_moves = (double)(n_empties + 1) / 2.0;
    const uint64_t boosted_time_limit = ai_time_limit_ggs_apply_capped_ambiguity_boost(
        board,
        time_limit,
        time_limit + bonus,
        remaining_time_msec,
        remaining_moves
    );
    if (show_log) {
        std::cerr << "ggs ambiguity close_moves " << close_moves << "/" << valid_moves
                  << " reliable " << reliable_close_moves
                  << " second_gap " << second_gap
                  << " bonus " << bonus
                  << " tl " << time_limit << " -> " << boosted_time_limit
                  << " moves" << close_move_str.str() << std::endl;
    }
    return boosted_time_limit;
}

constexpr int AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MIN_N_EMPTY = 36;
constexpr int AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MAX_N_EMPTY = 41;
constexpr uint64_t AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MIN_REMAINING_TIME = 25000ULL;
constexpr double AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MIN_BEST_VALUE = -14.0;
constexpr double AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MAX_BEST_VALUE = -3.0;
constexpr double AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MIN_PROBE_ADVANTAGE = 0.75;
constexpr int AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MIN_BEST_DEPTH = 14;
constexpr int AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MAX_MAIN_DEPTH = 30;
constexpr double AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MAX_MAIN_PROBABILITY = SELECTIVITY_PERCENTAGE[MPC_88_LEVEL];
constexpr int AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_SELECTIVE_END_MIN_DEPTH = 31;
constexpr int AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_SELECTIVE_END_MIN_BEST_DEPTH = 20;
constexpr int AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_SELECTIVE_END_MAX_VALUE = -10;
constexpr double AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_SELECTIVE_END_MAX_PROBABILITY = SELECTIVITY_PERCENTAGE[MPC_74_LEVEL];
constexpr double AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_SELECTIVE_END_MIN_PROBE_ADVANTAGE = 1.5;

inline const Ponder_elem* ai_time_limit_ggs_late_ambiguity_fallback(
    const Board &board,
    const std::vector<Ponder_elem> &move_list,
    const Search_result &search_result,
    uint64_t remaining_time_msec,
    bool show_log
) {
    const int n_empties = HW2 - board.n_discs();
    if (
        n_empties < AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MIN_N_EMPTY ||
        n_empties > AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MAX_N_EMPTY ||
        remaining_time_msec < AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MIN_REMAINING_TIME ||
        !is_valid_policy(search_result.policy)
    ) {
        return nullptr;
    }
    const bool shallow_main_candidate =
        search_result.depth <= AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MAX_MAIN_DEPTH &&
        search_result.probability <= AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MAX_MAIN_PROBABILITY;
    const bool selective_end_candidate =
        search_result.is_end_search &&
        search_result.depth >= AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_SELECTIVE_END_MIN_DEPTH &&
        search_result.probability <= AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_SELECTIVE_END_MAX_PROBABILITY &&
        search_result.value <= AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_SELECTIVE_END_MAX_VALUE;
    if (!shallow_main_candidate && !selective_end_candidate) {
        return nullptr;
    }

    const Ponder_elem *best = nullptr;
    const Ponder_elem *selected = nullptr;
    for (const Ponder_elem &elem: move_list) {
        if (elem.count <= 0 || !is_valid_policy(elem.flip.pos)) {
            continue;
        }
        if (best == nullptr || elem.value > best->value) {
            best = &elem;
        }
        if (elem.flip.pos == search_result.policy) {
            selected = &elem;
        }
    }
    const int min_best_depth =
        selective_end_candidate ?
            AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_SELECTIVE_END_MIN_BEST_DEPTH :
            AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MIN_BEST_DEPTH;
    const double min_probe_advantage =
        selective_end_candidate ?
            AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_SELECTIVE_END_MIN_PROBE_ADVANTAGE :
            AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MIN_PROBE_ADVANTAGE;
    if (
        best == nullptr ||
        selected == nullptr ||
        best->flip.pos == search_result.policy ||
        best->depth < min_best_depth ||
        best->value < AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MIN_BEST_VALUE ||
        best->value > AI_TL_GGS_LATE_AMBIGUITY_FALLBACK_MAX_BEST_VALUE ||
        best->value < selected->value + min_probe_advantage
    ) {
        return nullptr;
    }

    if (show_log) {
        std::cerr << "ggs late ambiguity fallback "
                  << idx_to_coord(search_result.policy) << "=" << to_fixed2_str(selected->value)
                  << " -> " << idx_to_coord(best->flip.pos) << "=" << to_fixed2_str(best->value)
                  << " main " << search_result.value << " depth "
                  << search_result.depth << "@" << search_result.probability << "%" << std::endl;
    }
    return best;
}

// Plays the close root candidates out before the main search. It compares the
// candidates with each other only: in a synchro match one game's value says
// little about the match, so neither the gate, the time nor the override
// depends on it. Disabled by default: in a warm-TT replay of 40 3-minute pairs
// its TT records did not speed up or change the main search, while giving its
// time to the main search at 50/49 empties completed 3.4 more iterations.
// Build with -DEGAROUCID_GGS_SELFPLAY_RESOLVE=1 to turn it on.
#ifndef EGAROUCID_GGS_SELFPLAY_RESOLVE
    #define EGAROUCID_GGS_SELFPLAY_RESOLVE 0
#endif
constexpr bool AI_TL_GGS_SELFPLAY_RESOLVE_ENABLED = EGAROUCID_GGS_SELFPLAY_RESOLVE != 0;
constexpr int AI_TL_GGS_SELFPLAY_RESOLVE_MIN_N_EMPTY = 36;
constexpr int AI_TL_GGS_SELFPLAY_RESOLVE_FULL_MIN_N_EMPTY = 42;
constexpr int AI_TL_GGS_SELFPLAY_RESOLVE_MAX_N_EMPTY = 50;
constexpr uint64_t AI_TL_GGS_SELFPLAY_RESOLVE_MIN_TIME_LIMIT = 20000ULL;
constexpr uint64_t AI_TL_GGS_SELFPLAY_RESOLVE_MIN_REMAINING_TIME = 70000ULL;
constexpr uint64_t AI_TL_GGS_SELFPLAY_RESOLVE_MIN_TIME = 6000ULL;
constexpr uint64_t AI_TL_GGS_SELFPLAY_RESOLVE_MAX_TIME = 20000ULL;
constexpr double AI_TL_GGS_SELFPLAY_RESOLVE_TIME_COE = 0.45;
constexpr uint64_t AI_TL_GGS_SELFPLAY_RESOLVE_LATE_MIN_TIME_LIMIT = 10000ULL;
constexpr uint64_t AI_TL_GGS_SELFPLAY_RESOLVE_LATE_MIN_REMAINING_TIME = 25000ULL;
constexpr uint64_t AI_TL_GGS_SELFPLAY_RESOLVE_LATE_MIN_TIME = 3500ULL;
constexpr uint64_t AI_TL_GGS_SELFPLAY_RESOLVE_LATE_MAX_TIME = 9000ULL;
constexpr double AI_TL_GGS_SELFPLAY_RESOLVE_LATE_TIME_COE = 0.42;
constexpr double AI_TL_GGS_SELFPLAY_RESOLVE_CLOSE_VALUE = 3.0;
constexpr double AI_TL_GGS_SELFPLAY_RESOLVE_MIN_RESULT_GAP = 1.0;
constexpr double AI_TL_GGS_SELFPLAY_RESOLVE_SINGLE_PASS_MIN_RESULT_GAP = 2.5;
constexpr double AI_TL_GGS_SELFPLAY_RESOLVE_SWITCH_MARGIN = 0.0;
constexpr int AI_TL_GGS_SELFPLAY_RESOLVE_INITIAL_LEVEL = 21;
constexpr int AI_TL_GGS_SELFPLAY_RESOLVE_MAX_GOOD_MOVES = 4;
constexpr int AI_TL_GGS_SELFPLAY_RESOLVE_LATE_MAX_GOOD_MOVES = 3;
constexpr int AI_TL_GGS_SELFPLAY_RESOLVE_MIN_SELFPLAYED_TOP_MOVES = 2;
constexpr int AI_TL_GGS_SELFPLAY_RESOLVE_MIN_REPEATED_TOP_COUNT = 2;

// After the opening the planned time limit is already the move cap, so the cap
// absorbs any ambiguity boost: skip the probe and give its time to the main
// search. 36 empties keep it while the selfplay resolver, which reads the
// probe's values, is on. The late fallback at 36 also reads them, but it never
// fired in the 3-minute games, while the probe took 5.6 s per pair at 36-29
// in the 2026-10-16 games.
inline bool ai_time_limit_ggs_plan_skips_ambiguity_probe(const Time_management_ggs_plan &plan, int n_empties) {
    if (plan.share_msec == 0ULL) {
        return false;
    }
    switch (plan.phase) {
        case Time_management_ggs_phase::midgame:
            return true;
        case Time_management_ggs_phase::early_endgame:
        case Time_management_ggs_phase::pre_complete:
            return !(AI_TL_GGS_SELFPLAY_RESOLVE_ENABLED && n_empties >= AI_TL_GGS_SELFPLAY_RESOLVE_MIN_N_EMPTY);
        default:
            return false;
    }
}

struct AI_TL_GGS_Selfplay_Resolve_Result {
    bool valid;
    int policy;
    double value;
    double second_value;
    int depth;
    uint_fast8_t mpc_level;
    bool is_endgame_search;
    int n_good_moves;
    int selfplayed_moves;
    int top_selfplay_count;
    int second_selfplay_count;
    bool top_two_selfplayed;
    bool top_two_selfplay_aligned;
    uint64_t allocated_time;
    uint64_t elapsed_time;
    bool early_confident;

    AI_TL_GGS_Selfplay_Resolve_Result()
        : valid(false),
          policy(MOVE_UNDEFINED),
          value(-INF),
          second_value(-INF),
          depth(0),
          mpc_level(MPC_74_LEVEL),
          is_endgame_search(false),
          n_good_moves(0),
          selfplayed_moves(0),
          top_selfplay_count(0),
          second_selfplay_count(0),
          top_two_selfplayed(false),
          top_two_selfplay_aligned(false),
          allocated_time(0ULL),
          elapsed_time(0ULL),
          early_confident(false) {}
};

struct AI_TL_GGS_Selfplay_Order_Status {
    bool confident;
    int first_idx;
    int second_idx;
    double gap;

    AI_TL_GGS_Selfplay_Order_Status()
        : confident(false), first_idx(-1), second_idx(-1), gap(-INF) {}
};

inline AI_TL_GGS_Selfplay_Order_Status ai_tl_ggs_selfplay_order_status(
    const std::vector<Ponder_elem> &move_list,
    int n_good_moves
) {
    AI_TL_GGS_Selfplay_Order_Status status;
    double first_value = -INF;
    double second_value = -INF;
    n_good_moves = std::min(n_good_moves, (int)move_list.size());
    for (int i = 0; i < n_good_moves; ++i) {
        if (move_list[i].value > first_value) {
            second_value = first_value;
            status.second_idx = status.first_idx;
            first_value = move_list[i].value;
            status.first_idx = i;
        } else if (move_list[i].value > second_value) {
            second_value = move_list[i].value;
            status.second_idx = i;
        }
    }
    if (status.first_idx < 0 || status.second_idx < 0) {
        return status;
    }
    status.gap = first_value - second_value;
    const Ponder_elem &first = move_list[status.first_idx];
    const Ponder_elem &second = move_list[status.second_idx];
    const bool aligned =
        first.selfplay_count > 0 &&
        second.selfplay_count > 0 &&
        first.selfplay_count == second.selfplay_count &&
        first.depth == second.depth &&
        first.mpc_level == second.mpc_level;
    const bool repeated =
        first.selfplay_count >= AI_TL_GGS_SELFPLAY_RESOLVE_MIN_REPEATED_TOP_COUNT &&
        second.selfplay_count >= AI_TL_GGS_SELFPLAY_RESOLVE_MIN_REPEATED_TOP_COUNT;
    status.confident =
        aligned &&
        (
            (repeated && status.gap >= AI_TL_GGS_SELFPLAY_RESOLVE_MIN_RESULT_GAP) ||
            status.gap >= AI_TL_GGS_SELFPLAY_RESOLVE_SINGLE_PASS_MIN_RESULT_GAP
        );
    return status;
}

inline uint64_t ai_time_limit_ggs_selfplay_resolve_time(const Board &board, uint64_t time_limit, uint64_t remaining_time_msec) {
    const int n_empties = HW2 - board.n_discs();
    const bool late_midgame = n_empties < AI_TL_GGS_SELFPLAY_RESOLVE_FULL_MIN_N_EMPTY;
    const uint64_t min_time_limit = late_midgame ?
        AI_TL_GGS_SELFPLAY_RESOLVE_LATE_MIN_TIME_LIMIT :
        AI_TL_GGS_SELFPLAY_RESOLVE_MIN_TIME_LIMIT;
    const uint64_t min_remaining_time = late_midgame ?
        AI_TL_GGS_SELFPLAY_RESOLVE_LATE_MIN_REMAINING_TIME :
        AI_TL_GGS_SELFPLAY_RESOLVE_MIN_REMAINING_TIME;
    if (
        n_empties < AI_TL_GGS_SELFPLAY_RESOLVE_MIN_N_EMPTY ||
        n_empties > AI_TL_GGS_SELFPLAY_RESOLVE_MAX_N_EMPTY ||
        time_limit < min_time_limit ||
        remaining_time_msec < min_remaining_time
    ) {
        return 0ULL;
    }
    const uint64_t max_time = late_midgame ?
        AI_TL_GGS_SELFPLAY_RESOLVE_LATE_MAX_TIME :
        AI_TL_GGS_SELFPLAY_RESOLVE_MAX_TIME;
    const uint64_t min_time = late_midgame ?
        AI_TL_GGS_SELFPLAY_RESOLVE_LATE_MIN_TIME :
        AI_TL_GGS_SELFPLAY_RESOLVE_MIN_TIME;
    const double time_coe = late_midgame ?
        AI_TL_GGS_SELFPLAY_RESOLVE_LATE_TIME_COE :
        AI_TL_GGS_SELFPLAY_RESOLVE_TIME_COE;
    const uint64_t remaining_divisor = late_midgame ? 10ULL : 8ULL;
    uint64_t selfplay_time = std::min<uint64_t>(
        max_time,
        (uint64_t)((double)time_limit * time_coe)
    );
    selfplay_time = std::min<uint64_t>(selfplay_time, remaining_time_msec / remaining_divisor);
    if (selfplay_time < min_time) {
        return 0ULL;
    }
    return selfplay_time;
}

inline AI_TL_GGS_Selfplay_Resolve_Result ai_time_limit_ggs_selfplay_resolve(
    const Board &board,
    std::vector<Ponder_elem> move_list,
    uint64_t time_limit,
    uint64_t remaining_time_msec,
    thread_id_t thread_id,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    bool show_log, const Time_management_ggs3_low_clock *low_clock = nullptr
#else
    bool show_log
#endif
) {
    AI_TL_GGS_Selfplay_Resolve_Result result;
    uint64_t selfplay_time = ai_time_limit_ggs_selfplay_resolve_time(board, time_limit, remaining_time_msec);
    if (selfplay_time == 0ULL || move_list.size() < 2) {
        return result;
    }

    double best_value = -INF;
    for (const Ponder_elem &elem: move_list) {
        if (elem.count > 0) {
            best_value = std::max(best_value, elem.value);
        }
    }
    if (best_value == -INF) {
        return result;
    }
    const bool late_midgame = (HW2 - board.n_discs()) < AI_TL_GGS_SELFPLAY_RESOLVE_FULL_MIN_N_EMPTY;

    int n_good_moves = 0;
    for (const Ponder_elem &elem: move_list) {
        if (elem.count <= 0 || elem.value < best_value - AI_TL_GGS_SELFPLAY_RESOLVE_CLOSE_VALUE) {
            continue;
        }
        ++n_good_moves;
    }
    n_good_moves = std::min(
        n_good_moves,
        late_midgame ? AI_TL_GGS_SELFPLAY_RESOLVE_LATE_MAX_GOOD_MOVES : AI_TL_GGS_SELFPLAY_RESOLVE_MAX_GOOD_MOVES
    );
    if (n_good_moves < 2) {
        return result;
    }

    if (show_log) {
        std::cerr << "ggs selfplay resolve tl " << selfplay_time
                  << " n_good_moves " << n_good_moves
                  << " best " << best_value << std::endl;
    }
    result.allocated_time = selfplay_time;
    std::vector<Ponder_elem> selfplay_move_list = ai_additional_selfplay(
        board,
        show_log,
        move_list,
        n_good_moves,
        AI_TL_GGS_SELFPLAY_RESOLVE_CLOSE_VALUE,
        selfplay_time,
        thread_id,
        AI_TL_GGS_SELFPLAY_RESOLVE_INITIAL_LEVEL,
        &result.elapsed_time,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        &result.early_confident, low_clock
#else
        &result.early_confident
#endif
    );
    if (selfplay_move_list.empty() || selfplay_move_list[0].count <= 0) {
        return result;
    }

    result.valid = is_valid_policy(selfplay_move_list[0].flip.pos);
    result.policy = selfplay_move_list[0].flip.pos;
    result.value = selfplay_move_list[0].value;
    result.depth = selfplay_move_list[0].depth;
    result.mpc_level = selfplay_move_list[0].mpc_level;
    result.is_endgame_search = selfplay_move_list[0].is_endgame_search;
    result.n_good_moves = n_good_moves;
    result.top_selfplay_count = selfplay_move_list[0].selfplay_count;
    for (int i = 0; i < n_good_moves && i < (int)selfplay_move_list.size(); ++i) {
        if (selfplay_move_list[i].selfplay_count > 0) {
            ++result.selfplayed_moves;
        }
    }
    if (selfplay_move_list.size() >= 2 && selfplay_move_list[1].count > 0) {
        result.second_value = selfplay_move_list[1].value;
        result.second_selfplay_count = selfplay_move_list[1].selfplay_count;
        result.top_two_selfplayed =
            selfplay_move_list[0].selfplay_count > 0 &&
            selfplay_move_list[1].selfplay_count > 0;
        result.top_two_selfplay_aligned =
            result.top_two_selfplayed &&
            selfplay_move_list[0].selfplay_count == selfplay_move_list[1].selfplay_count &&
            selfplay_move_list[0].depth == selfplay_move_list[1].depth &&
            selfplay_move_list[0].mpc_level == selfplay_move_list[1].mpc_level;
    }

    if (show_log) {
        std::cerr << "ggs selfplay resolve result "
                  << idx_to_coord(result.policy) << "=" << to_fixed2_str(result.value);
        if (result.second_value != -INF) {
            std::cerr << " second=" << to_fixed2_str(result.second_value);
        }
        std::cerr << " depth " << result.depth << "@" << SELECTIVITY_PERCENTAGE[result.mpc_level] << "%"
                  << " selfplayed " << result.selfplayed_moves << "/" << n_good_moves
                  << " top_counts " << result.top_selfplay_count << "/" << result.second_selfplay_count
                  << " aligned " << result.top_two_selfplay_aligned
                  << " time " << result.elapsed_time << "/" << result.allocated_time
                  << " returned " << (result.allocated_time > result.elapsed_time ? result.allocated_time - result.elapsed_time : 0ULL)
                  << " early_confident " << result.early_confident << std::endl;
    }
    return result;
}

inline bool ai_time_limit_ggs_selfplay_resolve_is_confident(const AI_TL_GGS_Selfplay_Resolve_Result &result) {
    const double result_gap = result.value - result.second_value;
    const bool repeated_top =
        result.top_selfplay_count >= AI_TL_GGS_SELFPLAY_RESOLVE_MIN_REPEATED_TOP_COUNT &&
        result.second_selfplay_count >= AI_TL_GGS_SELFPLAY_RESOLVE_MIN_REPEATED_TOP_COUNT;
    return
        result.top_two_selfplayed &&
        result.top_two_selfplay_aligned &&
        result.selfplayed_moves >= AI_TL_GGS_SELFPLAY_RESOLVE_MIN_SELFPLAYED_TOP_MOVES &&
        (
            (repeated_top && result_gap >= AI_TL_GGS_SELFPLAY_RESOLVE_MIN_RESULT_GAP) ||
            result_gap >= AI_TL_GGS_SELFPLAY_RESOLVE_SINGLE_PASS_MIN_RESULT_GAP
        );
}

struct AI_TL_GGS_Match_Revalidation_Pair {
    bool complete;
    int depth;
    uint_fast8_t mpc_level;
    int current_policy;
    int current_value;
    int alternative_policy;
    int alternative_value;

    AI_TL_GGS_Match_Revalidation_Pair()
        : complete(false),
          depth(-1),
          mpc_level(MPC_88_LEVEL),
          current_policy(MOVE_UNDEFINED),
          current_value(SCORE_UNDEFINED),
          alternative_policy(MOVE_UNDEFINED),
          alternative_value(SCORE_UNDEFINED) {}
};

inline bool ai_tl_ggs_run_bounded_root_search(
    const Board &board,
    int depth,
    uint_fast8_t mpc_level,
    uint64_t legal,
    bool use_multi_thread,
    thread_id_t thread_id,
    uint64_t time_limit,
    int *value,
    int *policy,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    uint64_t *nodes, const Time_management_ggs3_low_clock *low_clock = nullptr
#else
    uint64_t *nodes
#endif
) {
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    const auto future_deadline = low_clock != nullptr ?
        low_clock->wait_deadline(time_limit) : std::chrono::steady_clock::time_point{};
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    if (low_clock != nullptr) time_limit = low_clock->limit(time_limit, tim());
#endif
    if (legal == 0ULL || time_limit == 0ULL || !global_searching) {
        return false;
    }
    Search search(&board, mpc_level, use_multi_thread, false);
    search.thread_id = thread_id;
    bool local_searching = true;
    const uint64_t search_start = tim();
    std::future<std::pair<int, int>> future = std::async(
        std::launch::async,
        first_nega_scout_legal,
        &search,
        -SCORE_MAX,
        SCORE_MAX,
        depth,
        false,
        std::vector<Clog_result>(),
        legal,
        search_start,
        &local_searching
    );
    bool complete = false;
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    if (low_clock != nullptr) time_limit = low_clock->limit(time_limit, tim());
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    if ((low_clock != nullptr && low_clock->active ? future.wait_until(future_deadline) : future.wait_for(std::chrono::milliseconds(time_limit))) == std::future_status::ready) {
#else
    if (future.wait_for(std::chrono::milliseconds(time_limit)) == std::future_status::ready) {
#endif
        const std::pair<int, int> raw = future.get();
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
        if (search_cancellation_load(&local_searching) && global_searching && is_valid_policy(raw.second) && (legal & (1ULL << raw.second))) {
#else
        if (local_searching && global_searching && is_valid_policy(raw.second) && (legal & (1ULL << raw.second))) {
#endif
            *value = raw.first;
            *policy = raw.second;
            complete = true;
        }
    } else {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        search_cancellation_store(&local_searching, false);
#else
        local_searching = false;
#endif
        try {
            const std::pair<int, int> discarded = future.get();
            (void)discarded;
        } catch (const std::exception &e) {
        }
    }
    *nodes += search.n_nodes;
    if (complete) {
        report_search_progress(depth, SELECTIVITY_PERCENTAGE[mpc_level], *value);
    }
    return complete;
}

inline AI_TL_GGS_Match_Revalidation_Pair ai_tl_ggs_match_revalidate(
    const Board &board,
    const Search_result &main_result,
    int pair_value,
    uint64_t budget,
    bool use_multi_thread,
    thread_id_t thread_id,
    bool *searching,
    uint64_t *nodes,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    bool show_log, const Time_management_ggs3_low_clock *low_clock = nullptr
#else
    bool show_log
#endif
) {
    AI_TL_GGS_Match_Revalidation_Pair deepest_pair;
    if (
        budget == 0ULL ||
        searching == nullptr ||
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        !search_cancellation_load(searching) ||
#else
        !*searching ||
#endif
        !is_valid_policy(main_result.policy)
    ) {
        return deepest_pair;
    }
    const uint64_t legal = board.get_legal();
    const uint64_t alternative_legal = legal & ~(1ULL << main_result.policy);
    if (alternative_legal == 0ULL) {
        return deepest_pair;
    }

    const int maximum_depth = std::max(
        AI_TL_GGS_MATCH_REVALIDATE_MIN_DECISION_DEPTH,
        main_result.depth
    );
    const int start_depth = std::max(
        AI_TL_GGS_MATCH_REVALIDATE_SCREENING_MIN_DEPTH,
        maximum_depth - AI_TL_GGS_MATCH_REVALIDATE_DEPTH_BACKOFF
    );
    const uint64_t start = tim();
    uint64_t selected_alternative = alternative_legal;
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    for (int depth = start_depth; depth <= maximum_depth && global_searching && search_cancellation_load(searching); ++depth) {
#else
    for (int depth = start_depth; depth <= maximum_depth && global_searching && *searching; ++depth) {
#endif
        uint64_t remaining = get_this_search_time_limit(budget, tim() - start);
        if (remaining < 2ULL) {
            break;
        }
        const uint_fast8_t mpc_level =
            depth >= AI_TL_GGS_MID_VERIFY_93_MIN_DEPTH ? MPC_93_LEVEL : MPC_88_LEVEL;
        int alternative_value = SCORE_UNDEFINED;
        int alternative_policy = MOVE_UNDEFINED;
        // Screen every alternative once, then spend the remaining budget on a
        // same-depth comparison of the resulting top two candidates.  Repeating
        // the all-root search at every depth is too expensive for this path's
        // deliberately small (0.7--1.8 second) allocation.
        const bool screening = (selected_alternative & (selected_alternative - 1ULL)) != 0ULL;
        const uint64_t alternative_budget = std::max<uint64_t>(
            1ULL,
            remaining * (screening ? 7ULL : 1ULL) / (screening ? 10ULL : 2ULL)
        );
        if (!ai_tl_ggs_run_bounded_root_search(
                board,
                depth,
                mpc_level,
                selected_alternative,
                use_multi_thread,
                thread_id,
                alternative_budget,
                &alternative_value,
                &alternative_policy,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                nodes, low_clock
#else
                nodes
#endif
            )) {
            break;
        }
        if (screening) {
            selected_alternative = 1ULL << alternative_policy;
            if (show_log) {
                std::cerr << "ggs match-boundary screened alternative "
                          << idx_to_coord(alternative_policy) << " d" << depth
                          << "@" << SELECTIVITY_PERCENTAGE[mpc_level] << "%" << std::endl;
            }
        }

        remaining = get_this_search_time_limit(budget, tim() - start);
        if (remaining == 0ULL) {
            break;
        }
        int current_value = SCORE_UNDEFINED;
        int current_policy = MOVE_UNDEFINED;
        if (!ai_tl_ggs_run_bounded_root_search(
                board,
                depth,
                mpc_level,
                1ULL << main_result.policy,
                use_multi_thread,
                thread_id,
                remaining,
                &current_value,
                &current_policy,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
                nodes, low_clock
#else
                nodes
#endif
            )) {
            break;
        }

        if (depth >= AI_TL_GGS_MATCH_REVALIDATE_MIN_DECISION_DEPTH) {
            deepest_pair.complete = true;
            deepest_pair.depth = depth;
            deepest_pair.mpc_level = mpc_level;
            deepest_pair.current_policy = current_policy;
            deepest_pair.current_value = current_value;
            deepest_pair.alternative_policy = alternative_policy;
            deepest_pair.alternative_value = alternative_value;
        }
        if (show_log) {
            std::cerr << "ggs match-boundary pair d" << depth
                      << "@" << SELECTIVITY_PERCENTAGE[mpc_level] << "% "
                      << idx_to_coord(current_policy) << "=" << current_value << " "
                      << idx_to_coord(alternative_policy) << "=" << alternative_value
                      << " outcomes " << ai_tl_ggs_match_outcome(pair_value + current_value)
                      << "/" << ai_tl_ggs_match_outcome(pair_value + alternative_value)
                      << " elapsed " << tim() - start << " ms" << std::endl;
        }
    }
    return deepest_pair;
}

inline AI_TL_GGS_Pair_Outcome_Proof ai_tl_ggs_pair_target_nws(
    const Board &board,
    int target,
    uint64_t budget,
    bool use_multi_thread,
    thread_id_t thread_id,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    bool *searching, const Time_management_ggs3_low_clock *low_clock
#else
    bool *searching
#endif
) {
    AI_TL_GGS_Pair_Outcome_Proof proof;
    proof.target = target;
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    const auto future_deadline = low_clock != nullptr ?
        low_clock->wait_deadline(budget) : std::chrono::steady_clock::time_point{};
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    if (low_clock != nullptr) budget = low_clock->limit(budget, tim());
#endif
    const uint64_t legal = board.get_legal();
    if (
        budget == 0ULL ||
        !ai_endgame_mpc_level_allowed(HW2 - board.n_discs(), MPC_100_LEVEL) ||
        searching == nullptr ||
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        !search_cancellation_load(searching) ||
#else
        !*searching ||
#endif
        !global_searching ||
        legal == 0ULL ||
        proof.target > SCORE_MAX
    ) {
        return proof;
    }
    if (proof.target <= -SCORE_MAX) {
        uint64_t legal_copy = legal;
        proof.complete = true;
        proof.proved = true;
        proof.value = -SCORE_MAX;
        proof.policy = first_bit(&legal_copy);
        return proof;
    }

    const uint64_t start = tim();
    Search search(&board, MPC_100_LEVEL, use_multi_thread, false);
    search.thread_id = thread_id;
    bool local_searching = true;
    std::future<std::pair<int, int>> future = std::async(
        std::launch::async,
        first_nega_scout_legal,
        &search,
        proof.target - 1,
        proof.target,
        HW2 - board.n_discs(),
        true,
        std::vector<Clog_result>(),
        legal,
        start,
        &local_searching
    );
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    if (low_clock != nullptr) budget = low_clock->limit(budget, tim());
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    if ((low_clock != nullptr && low_clock->active ? future.wait_until(future_deadline) : future.wait_for(std::chrono::milliseconds(budget))) == std::future_status::ready) {
#else
    if (future.wait_for(std::chrono::milliseconds(budget)) == std::future_status::ready) {
#endif
        const std::pair<int, int> raw = future.get();
        proof.complete =
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
            search_cancellation_load(&local_searching) &&
#else
            local_searching &&
#endif
            global_searching &&
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            search_cancellation_load(searching) &&
#else
            *searching &&
#endif
            is_valid_policy(raw.second) &&
            (legal & (1ULL << raw.second));
        if (proof.complete) {
            proof.value = raw.first;
            proof.policy = raw.second;
            proof.proved = raw.first >= proof.target;
        }
    } else {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        search_cancellation_store(&local_searching, false);
#else
        local_searching = false;
#endif
        try {
            const std::pair<int, int> discarded = future.get();
            (void)discarded;
        } catch (const std::exception &e) {
        }
        proof.timed_out = true;
    }
    proof.nodes = search.n_nodes;
    proof.elapsed = tim() - start;
    if (proof.complete) {
        report_search_progress(HW2 - board.n_discs(), 100, proof.value);
    }
    return proof;
}
#endif

Search_result ai_time_limit(Board board, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, uint64_t remaining_time_msec, thread_id_t thread_id, bool *searching,
        const AI_Time_Limit_Match_Context *match_context = nullptr, bool contest_book = false) {
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    Search_result forced;
    if (ai_forced_move(board, &forced)) return forced;
#endif
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
    const auto verify_rescue_steady_start = std::chrono::steady_clock::now();
    const uint64_t verify_rescue_start = tim();
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    const auto low_clock_steady_start = std::chrono::steady_clock::now();
    const uint64_t low_clock_start = tim();
#endif
    const int initial_n_empties = match_context != nullptr ? match_context->initial_n_empties : TIME_MANAGEMENT_INITIAL_N_EMPTIES;
    uint64_t time_limit = calc_time_limit_ply(board, remaining_time_msec, show_log, initial_n_empties, contest_book);
#if IS_GGS_TOURNAMENT
    const uint64_t allocated_time_limit = time_limit;
    const Time_management_ggs_plan ggs_plan = time_management_ggs_make_plan(
        HW2 - board.n_discs(), remaining_time_msec, initial_n_empties, contest_book);
    // Whole-move bound (probe and boosts included) protecting later phases.
#if IS_GGS_3MIN && defined(EGAROUCID_GGS3_MID_EXTRA_MSEC) && EGAROUCID_GGS3_MID_EXTRA_MSEC > 0
    // Snapshot the caller's safe clock before any probe consumes time.
    // B-v2 opening weights already include the former midgame supplement.
    const uint64_t mid_extra_msec =
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
        ggs_plan.share_msec && ggs_plan.clock10s_v3_empties <= 50 ? 0ULL :
#endif
        time_management_ggs3_mid_extra_msec(HW2 - board.n_discs(), remaining_time_msec);
    const uint64_t base_move_cap = time_management_ggs_plan_move_cap(ggs_plan, allocated_time_limit);
    const uint64_t ordinary_move_cap = base_move_cap > 0ULL ? base_move_cap + mid_extra_msec : 0ULL;
#else
    const uint64_t ordinary_move_cap = time_management_ggs_plan_move_cap(ggs_plan, allocated_time_limit);
#endif
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
    const uint64_t dynamic_move_cap = ggs_plan.clock10s_v3_cap;
    const uint64_t ggs_plan_move_cap = ordinary_move_cap ? std::min(ordinary_move_cap, dynamic_move_cap) : dynamic_move_cap;
#else
    const uint64_t ggs_plan_move_cap = ordinary_move_cap;
#endif
    AI_TL_Iteration_Diagnostics iteration_diagnostics;
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
    // The same safe clock printed by ai_time_limit and used by c1's gate.
    iteration_diagnostics.enable_e45_step98 = HW2 - board.n_discs() == 45;
    iteration_diagnostics.e45_clock_msec = remaining_time_msec;
#endif
#if EGAROUCID_GGS3_S34_EXACT_CAP_ENABLED
    iteration_diagnostics.enable_s34_exact_cap = HW2 - board.n_discs() == 34;
#endif
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
    iteration_diagnostics.verify_rescue = Time_management_ggs3_verify_rescue(
        HW2 - board.n_discs(), remaining_time_msec, ggs_plan_move_cap,
        verify_rescue_start, verify_rescue_steady_start);
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    iteration_diagnostics.low_clock = Time_management_ggs3_low_clock(
        HW2 - board.n_discs(), remaining_time_msec, ggs_plan_move_cap, low_clock_start, low_clock_steady_start);
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
    iteration_diagnostics.low_clock.bind_move_cap(ggs_plan_move_cap, low_clock_start, low_clock_steady_start);
#endif
    if (iteration_diagnostics.low_clock.active) {
        time_limit = ai_tl_ggs3_low_clock_limit(time_limit, &iteration_diagnostics);
        if (show_log) {
            std::cerr << "ggs3-low-clock-cap n_empties=" << HW2 - board.n_discs()
                      << " r0_ms=" << remaining_time_msec
                      << " cap_ms=" << iteration_diagnostics.low_clock.cap_msec
                      << " old_limit_ms=" << ggs_plan_move_cap << std::endl;
        }
    }
#endif
    if (
        AI_TL_GGS_MATCH_REVALIDATION_ENABLED &&
        ai_tl_ggs_match_revalidation_gate(board, allocated_time_limit, match_context)
    ) {
        iteration_diagnostics.enable_match_revalidation = true;
        iteration_diagnostics.pair_value = match_context->pair_value;
    }
    if (ai_tl_ggs_pair_outcome_nws_gate(board, match_context)) {
        iteration_diagnostics.enable_pair_outcome_nws = true;
        iteration_diagnostics.pair_value = match_context->pair_value;
    }
#else
    (void)match_context;
#endif
    if (show_log) {
        std::cerr << "ai_time_limit start! tl " << time_limit << " remaining " << remaining_time_msec << " n_empties " << HW2 - board.n_discs() << " " << board.to_str() << std::endl;
    }
    uint64_t strt = tim();
    int n_empties = HW2 - board.n_discs();
    // if (n_empties >= 38 /*35*/ && time_limit >= 2000ULL) {
    //     bool get_values_searching = true;
    //     uint64_t get_values_tl = 600ULL;
    //     if (show_log) {
    //         std::cerr << "getting values tl " << get_values_tl << std::endl;
    //     }
    //     uint64_t strt_get_values = tim();
    //         std::vector<Ponder_elem> get_values_move_list = ai_get_values(board, show_log, get_values_tl, thread_id);
    //     uint64_t elapsed_get_values = tim() - strt_get_values;
    //     if (time_limit > elapsed_get_values) {
    //         time_limit -= elapsed_get_values;
    //     } else {
    //         time_limit = 10;
    //     }
    //     if (remaining_time_msec > elapsed_get_values) {
    //         remaining_time_msec -= elapsed_get_values;
    //     } else {
    //         remaining_time_msec = 0;
    //     }

    //     if (time_limit > 5000ULL && get_values_move_list.size() >= 2) {
    //         double best_value = get_values_move_list[0].value;
    //         int n_good_moves = 0;
    //         if (show_log) {
    //             std::cerr << "good moves (1):";
    //         }
    //         for (const Ponder_elem &elem: get_values_move_list) {
    //             if (elem.value >= best_value - AI_TL_ADDITIONAL_SEARCH_THRESHOLD * 2.0) {
    //                 ++n_good_moves;
    //                 if (show_log) {
    //                     std::cerr << " " << idx_to_coord(elem.flip.pos);
    //                 }
    //             }
    //         }
    //         if (show_log) {
    //             std::cerr << std::endl;
    //         }
    //         if (n_good_moves >= 2) {
    //             uint64_t align_moves_tl = 0;
    //             if (remaining_time_msec > 40000) {
    //                 align_moves_tl = std::min<uint64_t>(10000ULL, time_limit * 0.8);
    //             }
    //             uint64_t strt_align_move_levels = tim();
    //                 std::vector<Ponder_elem> after_move_list = ai_align_move_levels(board, show_log, get_values_move_list, n_good_moves, align_moves_tl, thread_id, 29);
    //             uint64_t elapsed_align_move_levels = tim() - strt_align_move_levels;
    //             if (time_limit > elapsed_align_move_levels) {
    //                 time_limit -= elapsed_align_move_levels;
    //             } else {
    //                 time_limit = 10;
    //             }
    //             if (remaining_time_msec > elapsed_align_move_levels) {
    //                 remaining_time_msec -= elapsed_align_move_levels;
    //             } else {
    //                 remaining_time_msec = 0;
    //             }

    //             double new_best_value = after_move_list[0].value;
    //             int new_n_good_moves = 0;
    //             if (show_log) {
    //                 std::cerr << "good moves (2):";
    //             }
    //             for (const Ponder_elem &elem: after_move_list) {
    //                 if (elem.value >= new_best_value - AI_TL_ADDITIONAL_SEARCH_THRESHOLD) {
    //                     ++new_n_good_moves;
    //                     if (show_log) {
    //                         std::cerr << " " << idx_to_coord(elem.flip.pos);
    //                     }
    //                 }
    //             }
    //             if (show_log) {
    //                 std::cerr << std::endl;
    //             }
    //             if (new_n_good_moves >= 2) {
    //                 time_limit = request_more_time(board, remaining_time_msec, time_limit, show_log);
    //             }
    //         }
    //     }
    // }
    // if (n_empties >= 33 && time_limit >= 1ULL) {
    //     Search_result presearch_result;
    //     ai_time_limit_presearch(board, use_multi_thread, show_log, time_limit, thread_id, searching, &presearch_result);
    //     if (is_valid_policy(presearch_result.policy)) {
    //         presearch_result.time = tim() - strt;
    //         presearch_result.nps = calc_nps(presearch_result.nodes, presearch_result.time);
    //         if (show_log) {
    //             std::cerr << "ai_time_limit selected by presearch " << idx_to_coord(presearch_result.policy) << " value " << presearch_result.value << " depth " << presearch_result.depth << "@" << presearch_result.probability << "%" << " time " << presearch_result.time << " " << board.to_str() << std::endl << std::endl;
    //         }
    //         return presearch_result;
    //     }
    //     time_limit = 1;
    // } else if (n_empties >= 31 && time_limit >= 2000ULL) {
    //     uint64_t presearch_time_limit = time_limit - AI_TL_MAIN_SEARCH_RESERVED_TIME;
    //     uint64_t strt_presearch = tim();
    //     Search_result presearch_result;
    //     ai_time_limit_presearch(board, use_multi_thread, show_log, presearch_time_limit, thread_id, searching, &presearch_result);
    //     uint64_t elapsed_presearch = tim() - strt_presearch;
    //     if (time_limit > elapsed_presearch) {
    //         time_limit -= elapsed_presearch;
    //     } else {
    //         time_limit = 1;
    //     }
    // }
    // if (n_empties >= 31 && time_limit >= 2000ULL) {
    //     uint64_t presearch_time_limit = time_limit - AI_TL_MAIN_SEARCH_RESERVED_TIME;
    //     uint64_t strt_presearch = tim();
    //     Search_result presearch_result;
    //     ai_time_limit_presearch(board, use_multi_thread, show_log, presearch_time_limit, thread_id, searching, &presearch_result);
    //     uint64_t elapsed_presearch = tim() - strt_presearch;
    //     if (time_limit > elapsed_presearch) {
    //         time_limit -= elapsed_presearch;
    //     } else {
    //         time_limit = 1;
    //     }
    // }
#if IS_GGS_TOURNAMENT
    AI_TL_GGS_Selfplay_Resolve_Result selfplay_resolve_result;
    std::vector<Ponder_elem> ambiguity_move_list;
    bool has_ambiguity_move_list = false;
    uint64_t ambiguity_probe_time = ai_time_limit_ggs_ambiguity_probe_time(board, time_limit, remaining_time_msec);
    if (ai_time_limit_ggs_plan_skips_ambiguity_probe(ggs_plan, HW2 - board.n_discs())) {
        ambiguity_probe_time = 0ULL;
    }
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
    // A capped PV can already be in the shared TT. Compare other legal moves
    // with the existing two-stage probe only out of the unspent surplus.
    // Child searches have at least 36 empties and cannot start exact search.
    if (ggs_plan.surplus_probe_msec && pop_count_ull(board.get_legal()) >= 2) {
        ambiguity_probe_time = ggs_plan.surplus_probe_msec;
        if (show_log) std::cerr << "ggs3-surplus-probe ms=" << ambiguity_probe_time << std::endl;
    }
#endif
    ambiguity_probe_time = ai_tl_ggs3_low_clock_limit(ambiguity_probe_time, &iteration_diagnostics);
#endif
    if (ambiguity_probe_time > 0ULL) {
        // The existing, larger-budget ambiguity path already compares root
        // candidates.  Do not stack the low-budget match-boundary reserve on
        // the exact 1.8-second overlap.
        iteration_diagnostics.enable_match_revalidation = false;
    }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    if (ambiguity_probe_time > 0ULL && global_searching && search_cancellation_load(searching)) {
#else
    if (ambiguity_probe_time > 0ULL && global_searching && *searching) {
#endif
        if (show_log) {
            std::cerr << "ggs ambiguity probe tl " << ambiguity_probe_time << std::endl;
        }
        uint64_t strt_ambiguity_probe = tim();
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        ambiguity_move_list = ai_get_values(board, show_log, ambiguity_probe_time, thread_id, &iteration_diagnostics.low_clock);
#else
        ambiguity_move_list = ai_get_values(board, show_log, ambiguity_probe_time, thread_id);
#endif
        has_ambiguity_move_list = true;
        uint64_t elapsed_ambiguity_probe = tim() - strt_ambiguity_probe;
        time_limit = std::max<uint64_t>(1ULL, get_this_search_time_limit(time_limit, elapsed_ambiguity_probe));
        if (remaining_time_msec > elapsed_ambiguity_probe) {
            remaining_time_msec -= elapsed_ambiguity_probe;
        } else {
            remaining_time_msec = 1ULL;
        }
        time_limit = ai_time_limit_ggs_ambiguity_boost(board, ambiguity_move_list, time_limit, remaining_time_msec, show_log);
        const bool end_boundary_ambiguous = ai_time_limit_ggs_end_boundary_is_ambiguous(ambiguity_move_list);
        const uint64_t end_boundary_time_limit = ai_time_limit_ggs_end_boundary_reserve_time(
            HW2 - board.n_discs(),
            end_boundary_ambiguous,
            time_limit,
            remaining_time_msec
        );
        if (show_log && end_boundary_time_limit > time_limit) {
            std::cerr << "ggs end-boundary reserve tl " << time_limit << " -> " << end_boundary_time_limit
                      << " remaining " << remaining_time_msec << std::endl;
        }
        time_limit = end_boundary_time_limit;
        if (ggs_plan_move_cap > 0ULL) {
            const uint64_t capped = std::max<uint64_t>(1ULL, get_this_search_time_limit(ggs_plan_move_cap, tim() - strt));
            if (capped < time_limit) {
                if (show_log) {
                    std::cerr << "ggs plan cap tl " << time_limit << " -> " << capped
                              << " move cap " << ggs_plan_move_cap << std::endl;
                }
                time_limit = capped;
            }
        }
    }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    if (AI_TL_GGS_SELFPLAY_RESOLVE_ENABLED && has_ambiguity_move_list && global_searching && search_cancellation_load(searching)) {
#else
    if (AI_TL_GGS_SELFPLAY_RESOLVE_ENABLED && has_ambiguity_move_list && global_searching && *searching) {
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        time_limit = ai_tl_ggs3_low_clock_limit(time_limit, &iteration_diagnostics);
#endif
        uint64_t strt_selfplay_resolve = tim();
        selfplay_resolve_result = ai_time_limit_ggs_selfplay_resolve(
            board,
            ambiguity_move_list,
            time_limit,
            remaining_time_msec,
            thread_id,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
            show_log, &iteration_diagnostics.low_clock
#else
            show_log
#endif
        );
        uint64_t elapsed_selfplay_resolve = tim() - strt_selfplay_resolve;
        time_limit = std::max<uint64_t>(1ULL, get_this_search_time_limit(time_limit, elapsed_selfplay_resolve));
        if (remaining_time_msec > elapsed_selfplay_resolve) {
            remaining_time_msec -= elapsed_selfplay_resolve;
        } else {
            remaining_time_msec = 1ULL;
        }
    }
#endif
#if IS_GGS_3MIN && defined(EGAROUCID_GGS3_MID_EXTRA_MSEC) && EGAROUCID_GGS3_MID_EXTRA_MSEC > 0
    if (mid_extra_msec > 0ULL) {
        // Add once after probes; their elapsed time still counts in the move cap.
        time_limit = time_management_ggs3_mid_main_limit(time_limit, mid_extra_msec, ggs_plan_move_cap, tim() - strt);
    }
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    time_limit = ai_tl_ggs3_low_clock_limit(time_limit, &iteration_diagnostics);
#endif
    if (show_log) {
        std::cerr << "ai_common main search tl " << time_limit << std::endl;
    }
    Search_result search_result = ai_common(
        board,
        -SCORE_MAX,
        SCORE_MAX,
        MAX_LEVEL,
        use_book,
        book_acc_level,
        use_multi_thread,
        show_log,
        board.get_legal(),
        false,
        time_limit,
        thread_id,
        searching,
#if IS_GGS_TOURNAMENT
#if EGAROUCID_GGS3_E45_STEP98_ENABLED
        iteration_diagnostics.enable_e45_step98 ? &iteration_diagnostics :
#endif
#if EGAROUCID_GGS3_S34_EXACT_CAP_ENABLED
        iteration_diagnostics.enable_s34_exact_cap ? &iteration_diagnostics :
#endif
#if EGAROUCID_GGS3_VERIFY_RESCUE_ENABLED
        (iteration_diagnostics.enable_match_revalidation || iteration_diagnostics.enable_pair_outcome_nws ||
            iteration_diagnostics.verify_rescue.eligible
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
            || iteration_diagnostics.low_clock.active
#endif
        ) ?
#elif EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        (iteration_diagnostics.enable_match_revalidation || iteration_diagnostics.enable_pair_outcome_nws || iteration_diagnostics.low_clock.active) ?
#else
        (iteration_diagnostics.enable_match_revalidation || iteration_diagnostics.enable_pair_outcome_nws) ?
#endif
            &iteration_diagnostics : nullptr
#else
        nullptr
#endif
    );
#if IS_GGS_TOURNAMENT
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    iteration_diagnostics.reserved_time_msec = ai_tl_ggs3_low_clock_limit(
        iteration_diagnostics.reserved_time_msec, &iteration_diagnostics);
#endif
    if (
        !search_result.is_exact_lower_bound &&
        iteration_diagnostics.reserve_held &&
        iteration_diagnostics.reserved_time_msec > 0ULL
    ) {
        uint64_t revalidation_nodes = 0ULL;
        const AI_TL_GGS_Match_Revalidation_Pair revalidated = ai_tl_ggs_match_revalidate(
            board,
            search_result,
            iteration_diagnostics.pair_value,
            iteration_diagnostics.reserved_time_msec,
            use_multi_thread,
            thread_id,
            searching,
            &revalidation_nodes,
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
            show_log, &iteration_diagnostics.low_clock
#else
            show_log
#endif
        );
        search_result.nodes += revalidation_nodes;
        // ai_common reports only the iterative-deepening portion.  The held
        // reserve is part of this move's real clock use, so keep the returned
        // diagnostics consistent with the actual GGS allocation as well.
        search_result.time = tim() - strt;
        search_result.nps = calc_nps(search_result.nodes, search_result.time);
        if (
            revalidated.complete &&
            ai_tl_ggs_match_revalidation_should_switch(
                iteration_diagnostics.pair_value,
                revalidated.current_value,
                revalidated.alternative_value
            )
        ) {
            if (show_log) {
                std::cerr << "ggs match-boundary switch "
                          << idx_to_coord(search_result.policy) << "=" << revalidated.current_value
                          << " -> " << idx_to_coord(revalidated.alternative_policy) << "=" << revalidated.alternative_value
                          << " d" << revalidated.depth << "@" << SELECTIVITY_PERCENTAGE[revalidated.mpc_level] << "%"
                          << " pair_value " << iteration_diagnostics.pair_value << std::endl;
            }
            search_result.policy = revalidated.alternative_policy;
            search_result.value = revalidated.alternative_value;
            search_result.depth = revalidated.depth;
            search_result.probability = SELECTIVITY_PERCENTAGE[revalidated.mpc_level];
            search_result.is_end_search = false;
        } else if (show_log) {
            std::cerr << "ggs match-boundary keep " << idx_to_coord(search_result.policy)
                      << " complete " << revalidated.complete;
            if (revalidated.complete) {
                std::cerr << " d" << revalidated.depth << "@" << SELECTIVITY_PERCENTAGE[revalidated.mpc_level] << "%"
                          << " current " << revalidated.current_value
                          << " alternative " << revalidated.alternative_value;
            }
            std::cerr << std::endl;
        }
    }
    if (
        !search_result.is_exact_lower_bound &&
        !ai_search_result_has_exact_value(board.n_discs(), search_result) &&
        selfplay_resolve_result.valid &&
        is_valid_policy(search_result.policy) &&
        selfplay_resolve_result.policy != search_result.policy &&
        ai_time_limit_ggs_selfplay_resolve_is_confident(selfplay_resolve_result) &&
        selfplay_resolve_result.value >= search_result.value + AI_TL_GGS_SELFPLAY_RESOLVE_SWITCH_MARGIN
    ) {
        if (show_log) {
            std::cerr << "ggs selfplay resolve overrides main "
                      << idx_to_coord(search_result.policy) << "=" << search_result.value
                      << " -> " << idx_to_coord(selfplay_resolve_result.policy) << "="
                      << to_fixed2_str(selfplay_resolve_result.value) << std::endl;
        }
        search_result.policy = selfplay_resolve_result.policy;
        search_result.value = (int)std::round(selfplay_resolve_result.value);
        search_result.depth = selfplay_resolve_result.depth;
        search_result.probability = SELECTIVITY_PERCENTAGE[selfplay_resolve_result.mpc_level];
        search_result.is_end_search = selfplay_resolve_result.is_endgame_search;
    }
    if (
        has_ambiguity_move_list &&
        !search_result.is_exact_lower_bound &&
        !ai_search_result_has_exact_value(board.n_discs(), search_result)
    ) {
        const Ponder_elem *late_fallback = ai_time_limit_ggs_late_ambiguity_fallback(
            board,
            ambiguity_move_list,
            search_result,
            remaining_time_msec,
            show_log
        );
        if (late_fallback != nullptr) {
            search_result.policy = late_fallback->flip.pos;
            const int fallback_value = (int)std::round(late_fallback->value);
            search_result.value = search_result.is_end_search ? std::min(search_result.value, fallback_value) : fallback_value;
            search_result.depth = late_fallback->depth;
            search_result.probability = SELECTIVITY_PERCENTAGE[late_fallback->mpc_level];
            search_result.is_end_search = late_fallback->is_endgame_search;
        }
    }
#endif
    const uint64_t whole_elapsed = tim() - strt;
    if (search_result.time < whole_elapsed) {
        search_result.time = whole_elapsed;
        search_result.nps = calc_nps(search_result.nodes, search_result.time);
    }
    if (show_log) {
        std::cerr << "ai_time_limit selected " << idx_to_coord(search_result.policy) << " value " << search_result.value << " depth " << search_result.depth << "@" << search_result.probability << "%" << " time " << whole_elapsed << " " << board.to_str() << std::endl << std::endl;
    }
    return search_result;
}

/*
    @brief Search for analyze command with explicit depth and selectivity

    @param board                board to solve
    @param depth                search depth (capped by the number of empty squares)
    @param mpc_level            MPC level
    @param use_multi_thread     search in multi thread?
    @param played_move          move played in the game
    @return the result in Analyze_result structure
*/
Analyze_result ai_analyze_depth(Board board, int depth, uint_fast8_t mpc_level, bool use_multi_thread, uint_fast8_t played_move) {
    depth = std::min(HW2 - board.n_discs(), depth);
    bool is_end_search = (HW2 - board.n_discs() == depth);
    if (is_end_search) {
        mpc_level = ai_endgame_root_mpc_level(depth, mpc_level);
    }
    bool searching = true;
    std::vector<Clog_result> clogs;
    uint64_t clog_nodes = 0;
    int clog_depth = std::min(depth, CLOG_SEARCH_MAX_DEPTH);
    if (mpc_level != MPC_100_LEVEL) {
        clogs = first_clog_search(board, &clog_nodes, clog_depth, board.get_legal(), &searching);
    }
    Search search(&board, mpc_level, use_multi_thread, false);
    uint64_t strt = tim();
    //thread_pool.tell_start_using();
    Analyze_result res = first_nega_scout_analyze(&search, -SCORE_MAX, SCORE_MAX, depth, is_end_search, clogs, clog_depth, played_move, strt, &searching);
    //thread_pool.tell_finish_using();
    return res;
}

/*
    @brief Search for analyze command

    @param board                board to solve
    @param level                level of AI
    @param use_multi_thread     search in multi thread?
    @param played_move          move played in the game
    @return the result in Analyze_result structure
*/
Analyze_result ai_analyze(Board board, int level, bool use_multi_thread, uint_fast8_t played_move) {
    int depth;
    bool is_mid_search;
    uint_fast8_t mpc_level;
    get_level(level, board.n_discs() - 4, &is_mid_search, &depth, &mpc_level);
    return ai_analyze_depth(board, depth, mpc_level, use_multi_thread, played_move);
}



Search_result ai_accept_loss(Board board, int level, int acceptable_loss) {
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    Search_result forced;
    if (ai_forced_move(board, &forced)) return forced;
#endif
    uint64_t strt = tim();
    Flip flip;
    int v = SCORE_UNDEFINED;
    uint64_t legal = board.get_legal();
    std::vector<std::pair<int, int>> moves;
    //thread_pool.tell_start_using();
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        calc_flip(&flip, &board, cell);
        board.move_board(&flip);
#if EGAROUCID_SKIP_SINGLE_AND_PASS
            // The child score is required to compare the parent's choices.
            Board child = board;
            const bool passed = !child.get_legal();
            if (passed) child.pass();
            int g = (passed ? 1 : -1) * ai_window(child, -SCORE_MAX, SCORE_MAX, level, true, 0, true, false).value;
#else
            int g = -ai(board, level, true, 0, true, false).value;
#endif
        board.undo_board(&flip);
        v = std::max(v, g);
        moves.emplace_back(std::make_pair(g, cell));
    }
    //thread_pool.tell_finish_using();
    std::vector<std::pair<int, int>> acceptable_moves;
    for (std::pair<int, int> move: moves) {
        if (move.first >= v - acceptable_loss)
            acceptable_moves.emplace_back(move);
    }
    int rnd_idx = myrandrange(0, (int)acceptable_moves.size());
    int use_policy = acceptable_moves[rnd_idx].second;
    int use_value = acceptable_moves[rnd_idx].first;
    Search_result res;
    res.depth = 1;
    res.nodes = 0;
    res.time = tim() - strt;
    res.nps = calc_nps(res.nodes, res.time);
    res.policy = use_policy;
    res.value = use_value;
    res.is_end_search = board.n_discs() == HW2 - 1;
    res.probability = SELECTIVITY_PERCENTAGE[MPC_100_LEVEL];
    return res;
}

std::vector<std::pair<int, Board>> get_legal_moves_and_representative_board(Board board) {
    std::vector<std::pair<int, Board>> legal_moves_and_representative_board;
    uint64_t legal = board.get_legal();
    Flip flip;
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        calc_flip(&flip, &board, cell);
        board.move_board(&flip);
            Board unique_board = representative_board(board);
            legal_moves_and_representative_board.emplace_back(std::make_pair((int)cell, unique_board));
        board.undo_board(&flip);
    }
    return legal_moves_and_representative_board;
}

std::vector<int> get_symmetry_moves_including_self(std::vector<std::pair<int, Board>> legal_moves_and_representative_board, Board board, int policy) {
    Flip flip;
    calc_flip(&flip, &board, policy);
    Board moved_unique_board = representative_board(board.move_copy(&flip));
    std::vector<int> res;
    for (std::pair<int, Board> &elem: legal_moves_and_representative_board) {
        if (elem.second == moved_unique_board) {
            res.emplace_back(elem.first);
        }
    }
    return res;
}

void ai_hint(Board board, int level, bool use_book, int book_acc_level, bool use_multi_thread, bool show_log, int n_display, double values[], int hint_types[]) {
    std::vector<std::pair<int, Board>> legal_moves_and_representative_board = get_legal_moves_and_representative_board(board);
    uint64_t legal = board.get_legal();
#ifndef NO_BOOK
    if (use_book) {
        std::vector<Book_value> links = book.get_all_moves_with_value(&board);
        for (Book_value &link: links) {
            values[link.policy] = link.value;
            hint_types[link.policy] = AI_TYPE_BOOK;
            legal ^= 1ULL << link.policy;
            --n_display;
        }
    }
#endif
    //thread_pool.tell_start_using();
    for (int search_level = 1; search_level <= level && global_searching; ++search_level) {
        //if (show_log) {
        //    std::cerr << "hint level " << search_level << " calculating" << std::endl;
        //}
        uint64_t search_legal = legal;
        for (int i = 0; i < n_display && search_legal && global_searching; ++i) {
            Search_result elem = ai_legal(board, search_level, use_book, book_acc_level, use_multi_thread, false, search_legal);
            if (global_searching && is_valid_policy(elem.policy) && (search_legal & (1ULL << elem.policy))) {
                search_legal ^= 1ULL << elem.policy;
                values[elem.policy] = elem.value;
                if (elem.is_end_search) {
                    hint_types[elem.policy] = (int)elem.probability;
                } else{
                    hint_types[elem.policy] = search_level;
                }
            }
        }
        for (std::pair<int, Board> &elem: legal_moves_and_representative_board) {
            int cell = elem.first;
            std::vector<int> symmetry_moves = get_symmetry_moves_including_self(legal_moves_and_representative_board, board, cell);
            if (symmetry_moves.size() > 1) {
                double avg = 0.0;
                std::vector<int> symmetry_same_level_moves;
                for (int symmetry_move: symmetry_moves) {
                    if (hint_types[symmetry_move] == hint_types[cell]) {
                        symmetry_same_level_moves.emplace_back(symmetry_move);
                        avg += values[symmetry_move];
                    }
                }
                avg /= symmetry_same_level_moves.size();
                if (symmetry_same_level_moves.size() > 1) {
                    for (int symmetry_move: symmetry_same_level_moves) {
                        values[symmetry_move] = avg;
                    }
                }
            }
        }
    }
    //thread_pool.tell_finish_using();
}

double selfplay_and_analyze(Board board, int level, bool show_log, thread_id_t thread_id, double before_val, bool *searching) {
    // Match-boundary verification needs every candidate to finish.  Keep the
    // normal midgame cap out of this deliberately stronger confirmation pass.
    Scoped_ybwc_mid_split_task_limit full_pool(THREAD_SIZE_INF);
    uint64_t strt = tim();
    // selfplay
    std::vector<Board> boards;
    Flip flip;
    int score_sgn = -1;
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    while (search_cancellation_load(searching)) {
#else
    while (*searching) {
#endif
        if (board.get_legal() == 0ULL) {
            board.pass();
            score_sgn *= -1;
            if (board.get_legal() == 0ULL) {
                if (show_log) {
                    std::cerr << " result " << score_sgn * board.score_player();
                }
                break;
            }
        }
        boards.emplace_back(board);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (search_cancellation_load(searching)) {
#else
        if (*searching) {
#endif
            Search_result search_result = ai_common(board, -SCORE_MAX, SCORE_MAX, level, false, 0, true, false, board.get_legal(), false, TIME_LIMIT_INF, thread_id, searching);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            if (search_cancellation_load(searching) && is_valid_policy(search_result.policy)) {
#else
            if (*searching && is_valid_policy(search_result.policy)) {
#endif
                if (show_log) {
                    std::cerr << idx_to_coord(search_result.policy);
                }
                if (board.n_discs() >= HW2 - 21 && boards.size()) { // complete search with last 21 empties in lv.17- (initial level)
                    if (show_log) {
                        std::cerr << "... result " << score_sgn * search_result.value;
                    }
                    break;
                }
                calc_flip(&flip, &board, search_result.policy);
                board.move_board(&flip);
                score_sgn *= -1;
            }
        }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (!(search_cancellation_load(searching))) {
#else
        if (!(*searching)) {
#endif
            if (show_log) {
                std::cerr << " terminated" << std::endl;
            }
            break;
        }
    }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    if (!(search_cancellation_load(searching))) {
#else
    if (!(*searching)) {
#endif
        return SCORE_UNDEFINED;
    }
    if (show_log) {
        std::cerr << " selfplay " << tim() - strt << " ms";
    }
    // analyze
    double res = SCORE_UNDEFINED;
    for (int i = boards.size() - 1; i >= 0; --i) {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (search_cancellation_load(searching)) {
#else
        if (*searching) {
#endif
            transposition_table.del(&boards[i], boards[i].hash());
            Search_result search_result = ai_common(boards[i], -SCORE_MAX, SCORE_MAX, level, false, 0, true, false, boards[i].get_legal(), false, TIME_LIMIT_INF, thread_id, searching);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            if (search_cancellation_load(searching)) {
#else
            if (*searching) {
#endif
                int v = search_result.value;
                if (i == 0) {
                    if (show_log) {
                        std::cerr << " analyzed raw " << -v;
                    }
                    if (search_result.is_end_search) {
                        res = -v;
                    } else {
                        res = (0.9 * before_val + 1.1 * -v) / 2.0;
                    }
                }
            }
        }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (!(search_cancellation_load(searching))) {
#else
        if (!(*searching)) {
#endif
            if (show_log) {
                std::cerr << " terminated" << std::endl;
            }
            break;
        }
    }
    return res;
}




Search_result selfplay_and_analyze_search_result(Board board, int level, bool show_log, thread_id_t thread_id, bool *searching) {
    Scoped_ybwc_mid_split_task_limit full_pool(THREAD_SIZE_INF);
    uint64_t strt = tim();
    Search_result res;
    // selfplay
    std::vector<Board> boards;
    Flip flip;
    int score_sgn = -1;
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    while (search_cancellation_load(searching)) {
#else
    while (*searching) {
#endif
        if (board.get_legal() == 0ULL) {
            board.pass();
            score_sgn *= -1;
            if (board.get_legal() == 0ULL) {
                if (show_log) {
                    std::cerr << " result " << score_sgn * board.score_player();
                }
                break;
            }
        }
        boards.emplace_back(board);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (search_cancellation_load(searching)) {
#else
        if (*searching) {
#endif
            Search_result search_result = ai_common(board, -SCORE_MAX, SCORE_MAX, level, false, 0, true, false, board.get_legal(), false, TIME_LIMIT_INF, thread_id, searching);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            if (search_cancellation_load(searching) && is_valid_policy(search_result.policy)) {
#else
            if (*searching && is_valid_policy(search_result.policy)) {
#endif
                if (show_log) {
                    std::cerr << idx_to_coord(search_result.policy);
                }
                if (board.n_discs() >= HW2 - 21 && boards.size()) { // complete search with last 21 empties in lv.17- (initial level)
                    if (show_log) {
                        std::cerr << "... result " << score_sgn * search_result.value;
                    }
                    break;
                }
                calc_flip(&flip, &board, search_result.policy);
                board.move_board(&flip);
                score_sgn *= -1;
            }
        }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (!(search_cancellation_load(searching))) {
#else
        if (!(*searching)) {
#endif
            if (show_log) {
                std::cerr << " terminated" << std::endl;
            }
            break;
        }
    }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    if (!(search_cancellation_load(searching))) {
#else
    if (!(*searching)) {
#endif
        return res;
    }
    if (show_log) {
        std::cerr << " selfplay " << tim() - strt << " ms";
    }
    // analyze
    for (int i = boards.size() - 1; i >= 0; --i) {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (search_cancellation_load(searching)) {
#else
        if (*searching) {
#endif
            transposition_table.del(&boards[i], boards[i].hash());
            Search_result search_result = ai_common(boards[i], -SCORE_MAX, SCORE_MAX, level, false, 0, true, false, boards[i].get_legal(), false, TIME_LIMIT_INF, thread_id, searching);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            if (search_cancellation_load(searching)) {
#else
            if (*searching) {
#endif
                int v = search_result.value;
                if (i == 0) {
                    if (show_log) {
                        std::cerr << " analyzed raw " << -v;
                    }
                    res.value = -v;
                    res.policy = search_result.policy;
                }
            }
        }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (!(search_cancellation_load(searching))) {
#else
        if (!(*searching)) {
#endif
            if (show_log) {
                std::cerr << " terminated" << std::endl;
            }
            break;
        }
    }
    std::cerr << std::endl;
    return res;
}


bool comp_ponder_elem(Ponder_elem &a, Ponder_elem &b) {
    if (a.count == b.count) {
        return a.value > b.value;
    }
    return a.count > b.count;
}

struct AI_Ponder_Iteration {
    int depth;
    uint_fast8_t mpc_level;
    bool is_end_search;
};

// The iterations ai_time_limit runs on a position with n_empties empties, in
// order, leaving out what depends on time: the dynamic-budget switch to the
// endgame search and stops at the time limit. Follows the depth and MPC
// steps of ai_time_limit's iteration loop and the fixed early-endgame
// switches of ai_tl_early_endgame_decision; the result matched every main
// search at 36-50 empties in the 2026-10-05/06 GGS search logs.
std::vector<AI_Ponder_Iteration> ai_ponder_main_schedule(int n_empties) {
    std::vector<AI_Ponder_Iteration> schedule;
    int depth = 1;
    uint_fast8_t mpc_level = MPC_100_LEVEL;
    bool is_end_search = false;
    while (true) {
        schedule.push_back(AI_Ponder_Iteration{depth, mpc_level, is_end_search});
        if (is_end_search) {
            if (mpc_level >= ai_endgame_max_mpc_level(n_empties)) {
                break;
            }
            mpc_level = ai_endgame_next_mpc_level(n_empties, mpc_level);
            continue;
        }
        // Zero elapsed time and time limit disable only the dynamic-budget branch.
        const AI_TL_Early_Endgame_Decision early_endgame = ai_tl_early_endgame_decision(
            n_empties, depth, mpc_level, false, true, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL
        );
        if (depth >= n_empties - IDSEARCH_ENDSEARCH_PRESEARCH_OFFSET_TIMELIMIT || early_endgame.start) {
            depth = n_empties;
            mpc_level = AI_TL_ENDGAME_INITIAL_MPC_LEVEL;
            is_end_search = true;
        } else if (depth <= 15 && depth < n_empties - 3) {
            depth += 3;
            if (depth > 13 && mpc_level == MPC_100_LEVEL) {
                mpc_level = MPC_74_LEVEL;
            }
        } else if (depth + 1 < 23) {
            ++depth;
            if (depth > 13 && mpc_level == MPC_100_LEVEL) {
                mpc_level = MPC_74_LEVEL;
            }
        } else if (mpc_level < get_ai_tl_mid_verify_mpc_level(depth)) {
            ++mpc_level;
        } else {
            ++depth;
            mpc_level = MPC_74_LEVEL;
        }
    }
    return schedule;
}

inline bool ai_ponder_uses_main_schedule(Board board) {
    return
        PONDER_USE_MAIN_SCHEDULE &&
        HW2 - board.n_discs() >= PONDER_MAIN_SCHEDULE_MIN_N_EMPTY &&
        board.get_legal() != 0ULL;
}

// One root search at the iteration's depth and MPC, called the way
// ai_time_limit runs each iteration (no iterative deepening inside).
Search_result ai_ponder_main_schedule_search(Board board, const AI_Ponder_Iteration &iteration, const std::vector<Clog_result> &clogs, thread_id_t thread_id, bool *searching) {
    Search search(&board, iteration.mpc_level, true, false);
    search.thread_id = thread_id;
    const uint64_t strt = tim();
    std::pair<int, int> id_result = first_nega_scout_legal(&search, -SCORE_MAX, SCORE_MAX, iteration.depth, iteration.is_end_search, clogs, board.get_legal(), strt, searching);
    Search_result result;
    result.policy = id_result.second;
    result.value = id_result.first;
    result.depth = iteration.depth;
    result.probability = SELECTIVITY_PERCENTAGE[iteration.mpc_level];
    result.is_end_search = iteration.is_end_search;
    result.nodes = search.n_nodes;
    result.time = tim() - strt;
    result.nps = calc_nps(result.nodes, result.time);
    return result;
}

#if EGAROUCID_LOOKAHEAD_PASS_FIX_ENABLED
// Ponder-only normalization. Explicit move masks in ordinary searches retain
// their existing meaning and are not replaced by a full legal-move set.
inline bool ai_ponder_normalize_child(Board *child, bool *terminal) {
    *terminal = false;
    if (child->get_legal() != 0ULL) return false;
    child->pass();
    *terminal = child->get_legal() == 0ULL;
    return true;
}

inline bool ai_ponder_child_result_valid(const Board &child, const Search_result &result, bool terminal) {
    if (result.value < -SCORE_MAX || result.value > SCORE_MAX || result.depth < 0 ||
        result.probability < 0 || result.probability > 100) return false;
    if (terminal) return result.policy == 64 && result.is_end_search && result.probability == 100;
    return is_valid_policy(result.policy) && (child.get_legal() & (1ULL << result.policy));
}
#endif

std::vector<Ponder_elem> ai_ponder(Board board, bool show_log, thread_id_t thread_id, bool *searching) {
    uint64_t legal = board.get_legal();
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    if (pop_count_ull(legal) <= 1) return {};
#endif
    if (legal == 0) {
        board.pass();
        legal = board.get_legal();
        if (legal == 0) {
            if (show_log) {
                std::cerr << "no ponder needed because of game over" << std::endl;
            }
            std::vector<Ponder_elem> empty_list;
            return empty_list;
        } else {
            std::cerr << "ponder pass found" << std::endl;
        }
    }
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    // Do not schedule a probe or publish a response for a forced reply.
    for (uint64_t moves = legal; moves; moves &= moves - 1) {
        Board child = board;
        Flip flip;
        calc_flip(&flip, &child, first_bit(&moves));
        child.move_board(&flip);
        if (pop_count_ull(child.get_legal()) <= 1) legal &= ~(1ULL << flip.pos);
    }
    if (!legal) return {};
#endif
    const int canput = pop_count_ull(legal);
    std::vector<Ponder_elem> move_list(canput);
    int idx = 0;
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        calc_flip(&move_list[idx].flip, &board, cell);
        move_list[idx].value = INF;
        move_list[idx].count = 0;
        move_list[idx].level = 0;
        move_list[idx].depth = 0;
        move_list[idx].mpc_level = MPC_74_LEVEL;
        move_list[idx].selfplay_count = 0;
        move_list[idx].is_endgame_search = false;
        move_list[idx].is_complete_search = false;
        ++idx;
    }
    const int max_depth = HW2 - board.n_discs() - 1;
    // Every child has max_depth empties, so they share one schedule.
    const std::vector<AI_Ponder_Iteration> main_schedule =
        PONDER_USE_MAIN_SCHEDULE && max_depth >= PONDER_MAIN_SCHEDULE_MIN_N_EMPTY ?
        ai_ponder_main_schedule(max_depth) : std::vector<AI_Ponder_Iteration>();
    std::vector<std::vector<Clog_result>> main_schedule_clogs(canput);
    std::vector<bool> main_schedule_clogs_ready(canput, false);
#if EGAROUCID_PONDER_FOCUS
    const bool use_focus = PONDER_USE_MAIN_SCHEDULE && !main_schedule.empty();
    std::vector<Ponder_Focus::Child> focus_children;
    if (use_focus) {
        for (const auto &move : move_list) {
            Board child = board.copy();
            Flip flip = move.flip;
            child.move_board(&flip);
#if EGAROUCID_LOOKAHEAD_PASS_FIX_ENABLED
            bool terminal;
            ai_ponder_normalize_child(&child, &terminal);
#endif
            focus_children.push_back({static_cast<int>(move.flip.pos), ai_ponder_uses_main_schedule(child)});
        }
    }
    Ponder_Focus focus(std::move(focus_children), EGAROUCID_PONDER_FOCUS_MARGIN);
#endif
#if EGAROUCID_PONDER_VISIT_LOG
    struct Visit {
        int policy, stage, depth, mpc_level, member;
        bool end, cancelled;
        double value;
        uint64_t elapsed;
    };
    std::vector<Visit> visits;
#endif
    int n_searched_all = 0;
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    while (search_cancellation_load(searching)) {
#else
    while (*searching) {
#endif
        bool all_complete = true;
        for (int i = 0; i < canput; ++i) {
            all_complete &= move_list[i].is_complete_search ||
                (move_list[i].is_endgame_search &&
                 !ai_endgame_mpc_level_allowed(max_depth, ai_endgame_next_mpc_level(max_depth, move_list[i].mpc_level)));
        }
        if (all_complete) {
            if (show_log) {
                std::cerr << "ponder completely searched" << std::endl;
            }
            break;
        }

        int selected_idx = -1;
#if EGAROUCID_PONDER_FOCUS
        if (use_focus) {
            selected_idx = focus.next();
        } else {
#endif
        double max_ucb = -INF - 1;
        for (int i = 0; i < canput; ++i) {
            double ucb = -INF;
            if (n_searched_all == 0) { // not searched at all
                ucb = move_list[i].value;
            } else if (move_list[i].count == 0) { // this node is not searched
                ucb = INF;
            } else if (move_list[i].is_complete_search ||
                       (move_list[i].is_endgame_search &&
                        !ai_endgame_mpc_level_allowed(max_depth, ai_endgame_next_mpc_level(max_depth, move_list[i].mpc_level)))) { // reached the allowed endgame limit
                ucb = -INF;
            } else {
                //double depth_weight = (double)std::min(10, move_list[i].depth) / (double)std::min(10, max_depth);
                ucb = move_list[i].value / (double)HW2 + PONDER_UCB_COE * sqrt(log(2.0 * (double)n_searched_all) / (double)move_list[i].count);
            }
            if (ucb > max_ucb) {
                selected_idx = i;
                max_ucb = ucb;
            }
        }
#if EGAROUCID_PONDER_FOCUS
        }
#endif
        //std::cerr << std::endl;
        if (selected_idx == -1) {
            if (show_log) {
                std::cerr << "ponder: no move selected n_moves " << canput << std::endl;
            }
            break;
        }
        Board n_board = board.copy();
        n_board.move_board(&move_list[selected_idx].flip);
#if EGAROUCID_LOOKAHEAD_PASS_FIX_ENABLED
        bool child_terminal;
        const bool child_opponent_passed = ai_ponder_normalize_child(&n_board, &child_terminal);
#endif
        int level = move_list[selected_idx].level + 1;
        // A child on the main schedule has run count iterations of it.
        const bool use_main_schedule =
            ai_ponder_uses_main_schedule(n_board) &&
            move_list[selected_idx].count < (int)main_schedule.size();
#if EGAROUCID_PONDER_VISIT_LOG
        const uint64_t visit_start = tim();
        const int visit_stage = move_list[selected_idx].count + 1;
        int visit_member = -1;
#if EGAROUCID_PONDER_FOCUS
        if (use_focus) visit_member = focus.child(selected_idx).member;
#endif
#endif
        Search_result search_result;
#if EGAROUCID_LOOKAHEAD_PASS_FIX_ENABLED
        if (child_terminal) {
            search_result.policy = 64;
            search_result.value = n_board.score_player();
            search_result.depth = 0;
            search_result.is_end_search = true;
            search_result.probability = 100;
        } else
#endif
        if (use_main_schedule) {
            if (!main_schedule_clogs_ready[selected_idx]) {
                uint64_t clog_nodes = 0;
                main_schedule_clogs[selected_idx] = first_clog_search(n_board, &clog_nodes, CLOG_SEARCH_MAX_DEPTH, n_board.get_legal(), searching);
                main_schedule_clogs_ready[selected_idx] = true;
            }
            search_result = ai_ponder_main_schedule_search(n_board, main_schedule[move_list[selected_idx].count], main_schedule_clogs[selected_idx], thread_id, searching);
        } else {
            search_result = ai_searching_thread_id(n_board, level, false, 0, true, false, thread_id, searching);
        }
#if EGAROUCID_LOOKAHEAD_PASS_FIX_ENABLED
        // Invalid/cancelled results must not become visits or completed solves.
        if (!ai_ponder_child_result_valid(n_board, search_result, child_terminal)) {
            if (show_log) std::cerr << "ponder invalid child result move "
                << idx_to_coord(move_list[selected_idx].flip.pos) << " value " << search_result.value << std::endl;
            break;
        }
        double v = child_opponent_passed ? search_result.value : -search_result.value;
#else
        double v = -search_result.value;
#endif
        if (PONDER_USE_SELFPLAY && move_list[selected_idx].depth >= PONDER_START_SELFPLAY_DEPTH && !move_list[selected_idx].is_endgame_search) { // selfplay
            double max_value = -INF;
            for (int i = 0; i < canput; ++i) {
                max_value = std::max(max_value, move_list[i].value);
            }
            if (v >= max_value - 3.25 && level >= 17) {
                // std::cerr << "ponder selfplay " << idx_to_coord(move_list[selected_idx].flip.pos) << " depth " << new_depth << std::endl;
                double selfplay_val = selfplay_and_analyze(n_board, level, false, thread_id, v, searching);
                if (selfplay_val != SCORE_UNDEFINED) {
                    v = selfplay_val;
                }
            }
        }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (search_cancellation_load(searching)) {
#else
        if (*searching) {
#endif
            move_list[selected_idx].level = level;
            bool is_mid_search;
            if (use_main_schedule) {
                const AI_Ponder_Iteration &iteration = main_schedule[move_list[selected_idx].count];
                is_mid_search = !iteration.is_end_search;
                move_list[selected_idx].depth = iteration.depth;
                move_list[selected_idx].mpc_level = iteration.mpc_level;
            } else {
                get_level(move_list[selected_idx].level, board.n_discs() - 4, &is_mid_search, &move_list[selected_idx].depth, &move_list[selected_idx].mpc_level);
            }
#if IS_GGS_3MIN
            // tree_search_legal may cap a fixed-level endgame request.
            if (search_result.is_end_search) {
                move_list[selected_idx].depth = search_result.depth;
                for (int i = 0; i < N_SELECTIVITY_LEVEL; ++i) {
                    if (SELECTIVITY_PERCENTAGE[i] == search_result.probability) {
                        move_list[selected_idx].mpc_level = i;
                        break;
                    }
                }
                is_mid_search = false;
            }
#endif
            move_list[selected_idx].is_endgame_search = !is_mid_search;
            move_list[selected_idx].is_complete_search = !is_mid_search && move_list[selected_idx].mpc_level == MPC_100_LEVEL;
            move_list[selected_idx].response_board_key = n_board.to_str();
            move_list[selected_idx].response = search_result;
#if EGAROUCID_LOOKAHEAD_PASS_FIX_ENABLED
            if (child_opponent_passed) {
                // The skipped opponent has no reply; do not cache our own move
                // as that opponent's response (also covers terminal children).
                move_list[selected_idx].response_board_key.clear();
                move_list[selected_idx].response.policy = MOVE_UNDEFINED;
            }
#endif
            ++move_list[selected_idx].count;
            if (move_list[selected_idx].value == INF || !is_mid_search) {
                move_list[selected_idx].value = v;
            } else {
                move_list[selected_idx].value = (0.9 * move_list[selected_idx].value + 1.1 * v) / 2.0;
            }
            ++n_searched_all;
#if EGAROUCID_PONDER_FOCUS
            if (use_focus) {
                const auto &move = move_list[selected_idx];
                const bool complete = move.is_complete_search ||
                    (move.is_endgame_search && !ai_endgame_mpc_level_allowed(max_depth, ai_endgame_next_mpc_level(max_depth, move.mpc_level)));
                focus.record(selected_idx, v, complete);
            }
#endif
        }
#if EGAROUCID_PONDER_VISIT_LOG
        const int visit_mpc = use_main_schedule ? main_schedule[visit_stage - 1].mpc_level :
            static_cast<int>(std::find(SELECTIVITY_PERCENTAGE, SELECTIVITY_PERCENTAGE + N_SELECTIVITY_LEVEL,
                search_result.probability) - SELECTIVITY_PERCENTAGE);
        visits.push_back({static_cast<int>(move_list[selected_idx].flip.pos), visit_stage,
            search_result.depth, visit_mpc, visit_member, search_result.is_end_search,
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            !search_cancellation_load(searching), v, tim() - visit_start});
#else
            !*searching, v, tim() - visit_start});
#endif
#endif
    }
#if EGAROUCID_PONDER_VISIT_LOG
    // Flush after cancellation/join, outside the timed Ponder visits.
    for (const auto &visit : visits) {
        std::cerr << "ponder visit move " << idx_to_coord(visit.policy)
            << " stage " << visit.stage << " kind " << (visit.end ? "end" : "mid")
            << " depth " << visit.depth << " mpc " << visit.mpc_level
            << " value " << visit.value << " time " << visit.elapsed
            << " member " << visit.member << " cancelled " << visit.cancelled << '\n';
    }
#if EGAROUCID_PONDER_FOCUS
    if (use_focus) {
        for (int i = 0; i < canput; ++i) {
            const auto &child = focus.child(i);
            std::cerr << "ponder focus final move " << idx_to_coord(child.policy)
                << " stage " << child.count << " member " << child.member
                << " frontier " << focus.frontier() << '\n';
        }
    }
#endif
#endif
    std::sort(move_list.begin(), move_list.end(), comp_ponder_elem);
    // if (show_log && n_searched_all) {
    //     std::cerr << "ponder loop " << n_searched_all << " in " << tim() - strt << " ms" << std::endl;
    //     std::cerr << "ponder board " << board.to_str() << std::endl;
    //     for (int i = 0; i < canput; ++i) {
    //         std::cerr << "pd " << idx_to_coord(move_list[i].flip.pos) << " value " << std::fixed << std::setprecision(2) << move_list[i].value;
    //         std::cerr << " count " << move_list[i].count << " level " << move_list[i].level << " depth " << move_list[i].depth << "@" << SELECTIVITY_PERCENTAGE[move_list[i].mpc_level] << "%";
    //         if (move_list[i].is_complete_search) {
    //             std::cerr << " complete";
    //         } else if (move_list[i].is_endgame_search) {
    //             std::cerr << " endgame";
    //         }
    //         std::cerr << std::endl;
    //     }
    //     std::cerr << std::endl;
    // }
    return move_list;
}

void print_ponder_result(std::vector<Ponder_elem> move_list) {
    std::cerr << "ponder result" << std::endl;
    for (int i = 0; i < move_list.size(); ++i) {
        std::cerr << "pd " << idx_to_coord(move_list[i].flip.pos) << " value " << to_fixed2_str(move_list[i].value);
        std::cerr << " count " << move_list[i].count << " level " << move_list[i].level << " depth " << move_list[i].depth << "@" << SELECTIVITY_PERCENTAGE[move_list[i].mpc_level] << "%";
        if (move_list[i].is_complete_search) {
            std::cerr << " complete";
        } else if (move_list[i].is_endgame_search) {
            std::cerr << " endgame";
        }
        std::cerr << std::endl;
    }
    std::cerr << std::endl;
}

bool comp_get_values_elem(Ponder_elem &a, Ponder_elem &b) {
    if (a.value == b.value) {
        if (a.depth == b.depth) {
            return a.mpc_level > b.mpc_level;
        }
        return a.depth > b.depth;
    }
    return a.value > b.value;
}

void ai_get_value_until(Board board, Ponder_elem *elem, uint64_t deadline, thread_id_t thread_id) {
    while (tim() < deadline && !elem->is_complete_search && global_searching) {
        Board n_board = board.copy();
        n_board.move_board(&elem->flip);
        const int max_depth = HW2 - n_board.n_discs();
        int new_depth = elem->depth + 1;
        uint_fast8_t new_mpc_level = elem->mpc_level;
        if (new_depth > max_depth) {
            new_depth = max_depth;
            new_mpc_level = ai_endgame_next_mpc_level(max_depth, new_mpc_level);
        } else if (new_depth > max_depth - PONDER_ENDSEARCH_PRESEARCH_OFFSET_TIMELIMIT) {
            new_depth = max_depth;
        }
        const bool new_is_end_search = new_depth == max_depth;
        if (new_is_end_search && !ai_endgame_mpc_level_allowed(max_depth, new_mpc_level)) {
            break;
        }
        const bool new_is_complete_search = new_is_end_search && new_mpc_level == MPC_100_LEVEL;
        Search search(&n_board, new_mpc_level, true, false);
        search.thread_id = thread_id;
        alignas(std::atomic_ref<bool>::required_alignment) bool n_searching = true;
        const uint64_t time_limit_this_search = deadline > tim() ? deadline - tim() : 0ULL;
        std::future<int> v_future = std::async(
            std::launch::async,
            nega_scout,
            &search,
            -SCORE_MAX,
            SCORE_MAX,
            new_depth,
            false,
            LEGAL_UNDEFINED,
            new_is_end_search,
            &n_searching
        );
        if (v_future.wait_for(std::chrono::milliseconds(time_limit_this_search)) == std::future_status::ready) {
            const int v = -v_future.get();
            if (global_searching && search_cancellation_load(&n_searching)) {
                if (elem->value == INF || new_is_end_search) {
                    elem->value = v;
                } else {
                    elem->value = (0.9 * elem->value + 1.1 * v) / 2.0;
                }
                elem->depth = new_depth;
                elem->mpc_level = new_mpc_level;
                elem->is_endgame_search = new_is_end_search;
                elem->is_complete_search = new_is_complete_search;
                ++elem->count;
            }
        } else {
            search_cancellation_store(&n_searching, false);
            try {
                (void)v_future.get();
            } catch (const std::exception &e) {
            }
        }
    }
}

void ai_get_value_after_start(
    Board board,
    Ponder_elem *elem,
    const std::atomic_bool *start,
    const uint64_t *deadline,
    thread_id_t thread_id
) {
    while (!start->load(std::memory_order_acquire) && global_searching) {
        std::this_thread::yield();
    }
    if (global_searching) {
        ai_get_value_until(board, elem, *deadline, thread_id);
    }
}

#if IS_GGS_TOURNAMENT
constexpr double AI_GET_VALUES_STAGE1_TIME_COE = 0.62;
constexpr uint64_t AI_GET_VALUES_TWO_STAGE_MIN_TIME = 400ULL;
constexpr int AI_GET_VALUES_STAGE2_MAX_CANDIDATES = 4;
constexpr double AI_GET_VALUES_STAGE2_MAX_GAP = 4.0;
#endif

int ai_get_values_search_stage(
    Board board,
    std::vector<Ponder_elem> *move_list,
    int n_candidates,
    uint64_t deadline,
    thread_id_t thread_id,
    bool use_candidate_parallel,
    int n_usable_threads
) {
    if (n_candidates <= 0 || tim() >= deadline || !global_searching) {
        return 0;
    }
    const uint64_t stage_time = deadline - tim();
    const uint64_t tl_per_move = std::max<uint64_t>(1ULL, stage_time / (uint64_t)n_candidates);
    int parallel_width = 1;
    if (use_candidate_parallel && n_candidates >= 2) {
        uint64_t parallel_deadline = 0ULL;
        std::atomic_bool start_candidates(false);
        std::vector<std::future<void>> tasks;
        const int target_parallel_width = std::min(
            n_candidates,
            std::min(n_usable_threads, thread_pool.get_n_idle() + 1)
        );
        tasks.reserve(target_parallel_width - 1);
        for (int i = 1; i < target_parallel_width; ++i) {
            bool pushed = false;
            tasks.emplace_back(thread_pool.push(
                thread_id,
                &pushed,
                std::bind(
                    ai_get_value_after_start,
                    board,
                    &(*move_list)[i],
                    &start_candidates,
                    &parallel_deadline,
                    thread_id
                )
            ));
            if (!pushed) {
                tasks.pop_back();
                break;
            }
        }
        parallel_width = (int)tasks.size() + 1;
        const uint64_t parallel_budget = tl_per_move * (uint64_t)parallel_width;
        parallel_deadline = std::min<uint64_t>(deadline, tim() + parallel_budget);
        start_candidates.store(true, std::memory_order_release);
        ai_get_value_until(board, &(*move_list)[0], parallel_deadline, thread_id);
        for (std::future<void> &task: tasks) {
            task.get();
        }
        for (int i = parallel_width; i < n_candidates && global_searching && tim() < deadline; ++i) {
            const uint64_t remaining = deadline - tim();
            const uint64_t candidate_time = std::max<uint64_t>(
                1ULL,
                remaining / (uint64_t)(n_candidates - i)
            );
            ai_get_value_until(board, &(*move_list)[i], std::min<uint64_t>(deadline, tim() + candidate_time), thread_id);
        }
    } else {
        for (int i = 0; i < n_candidates && global_searching && tim() < deadline; ++i) {
            const uint64_t remaining = deadline - tim();
            const uint64_t candidate_time = std::max<uint64_t>(
                1ULL,
                remaining / (uint64_t)(n_candidates - i)
            );
            ai_get_value_until(board, &(*move_list)[i], std::min<uint64_t>(deadline, tim() + candidate_time), thread_id);
        }
    }
    return parallel_width;
}

#if IS_GGS_TOURNAMENT
inline int ai_get_values_stage2_candidate_count(const std::vector<Ponder_elem> &move_list) {
    int valid_candidates = 0;
    while (valid_candidates < (int)move_list.size() && move_list[valid_candidates].count > 0) {
        ++valid_candidates;
    }
    if (valid_candidates < 2) {
        return valid_candidates;
    }
    int n_candidates = std::min(2, valid_candidates);
    const double best_value = move_list[0].value;
    while (
        n_candidates < valid_candidates &&
        n_candidates < AI_GET_VALUES_STAGE2_MAX_CANDIDATES &&
        move_list[n_candidates].value >= best_value - AI_GET_VALUES_STAGE2_MAX_GAP
    ) {
        ++n_candidates;
    }
    return n_candidates;
}
#endif

#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
std::vector<Ponder_elem> ai_get_values(Board board, bool show_log, uint64_t time_limit, thread_id_t thread_id, const Time_management_ggs3_low_clock *low_clock) {
#else
std::vector<Ponder_elem> ai_get_values(Board board, bool show_log, uint64_t time_limit, thread_id_t thread_id) {
#endif
    uint64_t strt = tim();
    uint64_t legal = board.get_legal();
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    if (pop_count_ull(legal) <= 1) return {};
#endif
    if (legal == 0) {
        board.pass();
        legal = board.get_legal();
        if (legal == 0) {
            if (show_log) {
                std::cerr << "get values game overgame over" << std::endl;
            }
            std::vector<Ponder_elem> empty_list;
            return empty_list;
        } else {
            std::cerr << "get values pass found" << std::endl;
        }
    }
    const int canput = pop_count_ull(legal);
    std::vector<Ponder_elem> move_list(canput);
    int idx = 0;
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        calc_flip(&move_list[idx].flip, &board, cell);
        move_list[idx].value = INF;
        move_list[idx].count = 0;
        move_list[idx].depth = 0;
        move_list[idx].mpc_level = MPC_74_LEVEL;
        move_list[idx].selfplay_count = 0;
        move_list[idx].is_endgame_search = false;
        move_list[idx].is_complete_search = false;
        ++idx;
    }
    int max_helper_threads = thread_pool.get_max_thread_size(thread_id);
    if (max_helper_threads == THREAD_SIZE_DEFAULT || max_helper_threads > thread_pool.size()) {
        max_helper_threads = thread_pool.size();
    }
    const int n_usable_threads = max_helper_threads + 1;
    const bool use_candidate_parallel =
        USE_AI_GET_VALUES_CANDIDATE_PARALLEL &&
        canput >= 2 &&
        n_usable_threads >= 2 &&
        thread_pool.get_n_idle() >= 1;
    if (show_log) {
        std::cerr << "get values tl " << time_limit
                  << " candidate parallel eligible " << use_candidate_parallel
                  << " usable threads " << n_usable_threads << std::endl;
    }
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    const uint64_t final_deadline = strt + (low_clock != nullptr ? low_clock->limit(time_limit, strt) : time_limit);
#else
    const uint64_t final_deadline = strt + time_limit;
#endif
#if IS_GGS_TOURNAMENT
    const bool use_two_stage = canput >= 3 && time_limit >= AI_GET_VALUES_TWO_STAGE_MIN_TIME;
    const uint64_t stage1_time = use_two_stage ?
        std::max<uint64_t>(1ULL, (uint64_t)((double)time_limit * AI_GET_VALUES_STAGE1_TIME_COE)) :
        time_limit;
#else
    const bool use_two_stage = false;
    const uint64_t stage1_time = time_limit;
#endif
    const uint64_t stage1_deadline = std::min<uint64_t>(final_deadline, strt + stage1_time);
    const int stage1_parallel_width = ai_get_values_search_stage(
        board,
        &move_list,
        canput,
        stage1_deadline,
        thread_id,
        use_candidate_parallel,
        n_usable_threads
    );
    std::sort(move_list.begin(), move_list.end(), comp_get_values_elem);
#if IS_GGS_TOURNAMENT
    int stage2_candidates = 0;
    int stage2_parallel_width = 0;
    if (use_two_stage && tim() < final_deadline && global_searching) {
        stage2_candidates = ai_get_values_stage2_candidate_count(move_list);
        stage2_parallel_width = ai_get_values_search_stage(
            board,
            &move_list,
            stage2_candidates,
            final_deadline,
            thread_id,
            use_candidate_parallel,
            n_usable_threads
        );
        std::sort(move_list.begin(), move_list.end(), comp_get_values_elem);
    }
#endif
    if (show_log) {
        std::cerr << "ai_get_values searched in " << tim() - strt << " ms" << std::endl;
        std::cerr << "ai_get_values stage1 parallel width " << stage1_parallel_width;
#if IS_GGS_TOURNAMENT
        std::cerr << " stage2 candidates " << stage2_candidates
                  << " parallel width " << stage2_parallel_width;
#endif
        std::cerr << std::endl;
        std::cerr << "ai_get_values board " << board.to_str() << std::endl;
        for (int i = 0; i < canput; ++i) {
            std::cerr << "gb " << idx_to_coord(move_list[i].flip.pos) << " value " << to_fixed2_str(move_list[i].value);
            std::cerr << " count " << move_list[i].count << " depth " << move_list[i].depth << "@" << SELECTIVITY_PERCENTAGE[move_list[i].mpc_level] << "%";
            if (move_list[i].is_complete_search) {
                std::cerr << " complete";
            } else if (move_list[i].is_endgame_search) {
                std::cerr << " endgame";
            }
            std::cerr << std::endl;
        }
    }
    return move_list;
}

std::vector<Ponder_elem> ai_align_move_levels(Board board, bool show_log, std::vector<Ponder_elem> move_list, int n_good_moves, uint64_t time_limit, thread_id_t thread_id, int aligned_min_level) {
    uint64_t strt = tim();
    if (show_log) {
        std::cerr << "align levels tl " << time_limit << " n_good_moves " << n_good_moves << " out of " << move_list.size() << std::endl;
    }
    while (tim() - strt < time_limit) {
        int min_depth = 100;
        for (int i = 0; i < n_good_moves; ++i) {
            min_depth = std::min(min_depth, move_list[i].depth);
        }
        if (min_depth >= aligned_min_level) {
            std::cerr << "min depth >= " << aligned_min_level << std::endl;
            break;
        }
        bool level_aligned = true;
        for (int i = 0; i < n_good_moves; ++i) {
            if (move_list[i].depth != move_list[0].depth || move_list[i].mpc_level != move_list[0].mpc_level) {
                level_aligned = false;
                break;
            }
        }
        if (level_aligned && min_depth >= aligned_min_level) {
            if (show_log) {
                std::cerr << "level aligned & min depth >= " << aligned_min_level << std::endl;
            }
            break;
        }
        int min_depth2 = INF;
        uint_fast8_t min_mpc_level = 100;
        int selected_idx = -1;
        for (int i = 0; i < n_good_moves; ++i) {
            if (move_list[i].depth < min_depth2) {
                min_depth2 = move_list[i].depth;
                min_mpc_level = move_list[i].mpc_level;
                selected_idx = i;
            } else if (move_list[i].depth == min_depth2 && move_list[i].mpc_level < min_mpc_level) {
                min_mpc_level = move_list[i].mpc_level;
                selected_idx = i;
            }
        }
        if (move_list[selected_idx].is_complete_search) {
            if (show_log) {
                std::cerr << "completely searched" << std::endl;
            }
            break;
        }
        Board n_board = board.copy();
        n_board.move_board(&move_list[selected_idx].flip);
        int max_depth = HW2 - n_board.n_discs();
        int new_depth = move_list[selected_idx].depth + 1;
        uint_fast8_t new_mpc_level = move_list[selected_idx].mpc_level;
        if (new_depth > max_depth) {
            new_depth = max_depth;
            new_mpc_level = ai_endgame_next_mpc_level(max_depth, new_mpc_level);
        } else if (new_depth > max_depth - PONDER_ENDSEARCH_PRESEARCH_OFFSET_TIMELIMIT) {
            new_depth = max_depth;
        }
        bool new_is_end_search = (new_depth == max_depth);
        if (new_is_end_search && !ai_endgame_mpc_level_allowed(max_depth, new_mpc_level)) {
            break;
        }
        bool new_is_complete_search = new_is_end_search && new_mpc_level == MPC_100_LEVEL;
        Search search(&n_board, new_mpc_level, true, false);
        search.thread_id = thread_id;
        bool n_searching = true;
        uint64_t time_limit_this_search = get_this_search_time_limit(time_limit, tim() - strt);
        std::future<int> v_future = std::async(std::launch::async, nega_scout, &search, -SCORE_MAX, SCORE_MAX, new_depth, false, LEGAL_UNDEFINED, new_is_end_search, &n_searching);
        if (v_future.wait_for(std::chrono::milliseconds(time_limit_this_search)) == std::future_status::ready) {
            int v = -v_future.get();
            if (global_searching) {
                if (move_list[selected_idx].value == INF || new_is_end_search) {
                    move_list[selected_idx].value = v;
                } else {
                    move_list[selected_idx].value = (0.9 * move_list[selected_idx].value + 1.1 * v) / 2.0;
                }
                // double max_value = -INF;
                // for (int i = 0; i < n_good_moves; ++i) {
                //     max_value = std::max(max_value, move_list[i].value);
                // }
                // // additional selfplay & analyze
                // if (move_list[selected_idx].value >= max_value - 1.0) {
                //     int level = std::min(21, get_level_from_depth_mpc_level(n_board.n_discs(), new_depth, new_mpc_level));
                //     bool n_searching2 = true;
                //     if (show_log) {
                //         std::cerr << "try selfplay " << idx_to_coord(move_list[selected_idx].flip.pos) << " level " << level << " val " << move_list[selected_idx].value << " max " << max_value << " ";
                //     }
                //     std::future<double> selfplay_future = std::async(std::launch::async, selfplay_and_analyze, n_board, level, show_log, thread_id, move_list[selected_idx].value, &n_searching2);
                //     uint64_t time_limit_selfplay = get_this_search_time_limit(time_limit, tim() - strt);
                //     if (selfplay_future.wait_for(std::chrono::milliseconds(time_limit_selfplay)) == std::future_status::ready) {
                //         double selfplay_val = selfplay_future.get();
                //         if (selfplay_val != SCORE_UNDEFINED) {
                //             if (show_log) {
                //                 std::cerr << " selfplay success " << move_list[selected_idx].value << " & " << selfplay_val;
                //             }
                //             move_list[selected_idx].value = (1.2 * move_list[selected_idx].value + 0.8 * selfplay_val) / 2.0;
                //             if (show_log) {
                //                 std::cerr << " -> " << move_list[selected_idx].value << std::endl;
                //             }
                //         }
                //     } else {
                //         n_searching2 = false;
                //         try {
                //             selfplay_future.get();
                //         } catch (const std::exception &e) {
                //         }
                //     }
                // }
                move_list[selected_idx].depth = new_depth;
                move_list[selected_idx].mpc_level = new_mpc_level;
                move_list[selected_idx].is_endgame_search = new_is_end_search;
                move_list[selected_idx].is_complete_search = new_is_complete_search;
                ++move_list[selected_idx].count;
            }
        } else {
            n_searching = false;
            try {
                (void)v_future.get();
            } catch (const std::exception &e) {
            }
        }
    }
    std::sort(move_list.begin(), move_list.end(), comp_get_values_elem);
    if (show_log) {
        std::cerr << "ai_align_move_levels searched in " << tim() - strt << " ms" << std::endl;
        std::cerr << "ai_align_move_levels board " << board.to_str() << std::endl;
        for (int i = 0; i < n_good_moves; ++i) {
            std::cerr << "ag " << idx_to_coord(move_list[i].flip.pos) << " value " << to_fixed2_str(move_list[i].value);
            std::cerr << " count " << move_list[i].count << " depth " << move_list[i].depth << "@" << SELECTIVITY_PERCENTAGE[move_list[i].mpc_level] << "%";
            if (move_list[i].is_complete_search) {
                std::cerr << " complete";
            } else if (move_list[i].is_endgame_search) {
                std::cerr << " endgame";
            }
            std::cerr << std::endl;
        }
    }
    return move_list;
}

#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
std::vector<Ponder_elem> ai_additional_selfplay(Board board, bool show_log, std::vector<Ponder_elem> move_list, int n_good_moves, double threshold, uint64_t time_limit, thread_id_t thread_id, int initial_level, uint64_t *elapsed_out, bool *early_confident_out, const Time_management_ggs3_low_clock *low_clock) {
#else
std::vector<Ponder_elem> ai_additional_selfplay(Board board, bool show_log, std::vector<Ponder_elem> move_list, int n_good_moves, double threshold, uint64_t time_limit, thread_id_t thread_id, int initial_level, uint64_t *elapsed_out, bool *early_confident_out) {
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    const auto selfplay_steady_start = std::chrono::steady_clock::now();
#endif
    uint64_t strt = tim();
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
    if (low_clock != nullptr) time_limit = low_clock->limit(time_limit, strt);
#endif
    if (elapsed_out != nullptr) {
        *elapsed_out = 0ULL;
    }
    if (early_confident_out != nullptr) {
        *early_confident_out = false;
    }
    if (show_log) {
        std::cerr << "additional selfplay tl " << time_limit << " n_good_moves " << n_good_moves << " out of " << move_list.size() << std::endl;
    }
    const int max_depth = HW2 - board.n_discs() - 1;
    initial_level = std::max(1, initial_level);
    constexpr int n_same_level = 1;
    std::vector<int> levels;
    for (int i = 0; i < n_good_moves; ++i) {
        levels.emplace_back(initial_level * n_same_level);
    }
    // selfplay & analyze
    while (tim() - strt < time_limit) {
#if IS_GGS_TOURNAMENT
        const AI_TL_GGS_Selfplay_Order_Status order_status =
            ai_tl_ggs_selfplay_order_status(move_list, n_good_moves);
        if (order_status.confident) {
            if (early_confident_out != nullptr) {
                *early_confident_out = true;
            }
            if (show_log) {
                std::cerr << "selfplay order established "
                          << idx_to_coord(move_list[order_status.first_idx].flip.pos) << "/"
                          << idx_to_coord(move_list[order_status.second_idx].flip.pos)
                          << " gap " << to_fixed2_str(order_status.gap)
                          << " counts " << move_list[order_status.first_idx].selfplay_count << "/"
                          << move_list[order_status.second_idx].selfplay_count
                          << " time " << tim() - strt << " ms" << std::endl;
            }
            break;
        }
#endif
        double first_val = -INF, second_val = -INF;
        int first_level = -1, second_level = -1;
        for (int i = 0; i < n_good_moves; ++i) {
            if (move_list[i].value > first_val) {
                second_val = first_val;
                first_val = move_list[i].value;
                first_level = (levels[i] - 1) / n_same_level;
            } else if (move_list[i].value > second_val) {
                second_val = move_list[i].value;
                second_level = (levels[i] - 1) / n_same_level;
            }
        }
        if (
            (first_val - second_val > threshold * 1.114 && first_level >= 25 && second_level >= 25) || 
            first_val - second_val > threshold * 1.686
        ) {
            if (show_log) {
                std::cerr << "enough differences found first " << first_val << "@lv." << first_level << " second " << second_val << "@lv." << second_level << std::endl;
            }
            break;
        }
        double max_val = -INF;
        int selected_idx = -1;
        int min_selfplay_count = INF;
        for (int i = 0; i < n_good_moves; ++i) {
            if (!(move_list[i].is_endgame_search && move_list[i].mpc_level >= MPC_99_LEVEL)) {
                min_selfplay_count = std::min(min_selfplay_count, move_list[i].selfplay_count);
            }
        }
        if (min_selfplay_count < AI_TL_ADDITIONAL_SELFPLAY_BALANCED_PASSES) {
            for (int i = 0; i < n_good_moves; ++i) {
                if (
                    !(move_list[i].is_endgame_search && move_list[i].mpc_level >= MPC_99_LEVEL) &&
                    move_list[i].selfplay_count == min_selfplay_count
                ) {
                    selected_idx = i;
                    break;
                }
            }
        } else {
            for (int i = 0; i < n_good_moves; ++i) {
                if (!(move_list[i].is_endgame_search && move_list[i].mpc_level >= MPC_99_LEVEL)) {
                    double val = move_list[i].value + myrandom() * threshold * 2.0 + (double)(60 - initial_level - levels[i] / n_same_level) * 0.5; // 2 level for 1 score
                    if (val > max_val) {
                        max_val = val;
                        selected_idx = i;
                    }
                }
            }
        }
        if (selected_idx == -1) {
            if (show_log) {
                std::cerr << "enough searched" << std::endl;
            }
            break;
        }
        int level = levels[selected_idx] / n_same_level;
        std::cerr << "move " << idx_to_coord(move_list[selected_idx].flip.pos) << " selfplay lv." << level << " ";
        Board n_board = board.copy();
        n_board.move_board(&move_list[selected_idx].flip);
        uint64_t tl_selfplay = 1;
        uint64_t elapsed_now = tim() - strt;
        if (elapsed_now < time_limit) {
            tl_selfplay = time_limit - elapsed_now;
        }
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        if (low_clock != nullptr) {
            tl_selfplay = low_clock->limit(tl_selfplay, tim());
            if (low_clock->active && tl_selfplay == 0ULL) break;
        }
#endif
        bool searching = true;
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        const auto selfplay_future_deadline = low_clock != nullptr ?
            low_clock->wait_deadline(time_limit, selfplay_steady_start) : std::chrono::steady_clock::time_point{};
#endif
        std::future<double> selfplay_future = std::async(std::launch::async, selfplay_and_analyze, n_board, level, true, thread_id, move_list[selected_idx].value, &searching);
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        if (low_clock != nullptr) tl_selfplay = low_clock->limit(tl_selfplay, tim());
#endif
#if EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP_ENABLED
        if ((low_clock != nullptr && low_clock->active ? selfplay_future.wait_until(selfplay_future_deadline) : selfplay_future.wait_for(std::chrono::milliseconds(tl_selfplay))) == std::future_status::ready) {
#else
        if (selfplay_future.wait_for(std::chrono::milliseconds(tl_selfplay)) == std::future_status::ready) {
#endif
            double selfplay_val = selfplay_future.get();
            if (selfplay_val != SCORE_UNDEFINED) {
                move_list[selected_idx].value = selfplay_val;
                int depth;
                uint_fast8_t mpc_level;
                bool is_mid_search;
                get_level(level, n_board.n_discs() - 4, &is_mid_search, &depth, &mpc_level);
                if (depth >= HW2 - n_board.n_discs()) {
                    mpc_level = std::min(mpc_level, ai_endgame_max_mpc_level(HW2 - n_board.n_discs()));
                }
                move_list[selected_idx].depth = depth;
                move_list[selected_idx].mpc_level = mpc_level;
                move_list[selected_idx].is_endgame_search = (HW2 - n_board.n_discs()) <= depth;
                move_list[selected_idx].is_complete_search = move_list[selected_idx].is_endgame_search && mpc_level == MPC_100_LEVEL;
                ++move_list[selected_idx].count;
                ++move_list[selected_idx].selfplay_count;
                std::cerr << " value " << move_list[selected_idx].value << " depth " << depth << "@" << SELECTIVITY_PERCENTAGE[mpc_level] << "% " << tim() - strt << " ms" << std::endl;
                ++levels[selected_idx];
            }
        } else {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            search_cancellation_store(&searching, false);
#else
            searching = false;
#endif
            (void)selfplay_future.get();
        }
    }
    if (elapsed_out != nullptr) {
        *elapsed_out = tim() - strt;
    }
    std::sort(move_list.begin(), move_list.end(), comp_get_values_elem);
    if (show_log) {
        std::cerr << "ai_additional_selfplay searched in " << tim() - strt << " ms" << std::endl;
        std::cerr << "ai_additional_selfplay board " << board.to_str() << std::endl;
        for (int i = 0; i < n_good_moves; ++i) {
            std::cerr << "sm " << idx_to_coord(move_list[i].flip.pos) << " value " << to_fixed2_str(move_list[i].value);
            std::cerr << " count " << move_list[i].count << " depth " << move_list[i].depth << "@" << SELECTIVITY_PERCENTAGE[move_list[i].mpc_level] << "%";
            if (move_list[i].is_complete_search) {
                std::cerr << " complete";
            } else if (move_list[i].is_endgame_search) {
                std::cerr << " endgame";
            }
            std::cerr << std::endl;
        }
    }
    return move_list;
}

Search_result ai_range(Board board, int level, int score_min, int score_max, bool *searching) {
    std::vector<Search_result> moves_in_range;
    uint64_t legal = board.get_legal();
    for (uint_fast8_t cell = first_bit(&legal); legal && *searching; cell = next_bit(&legal)) {
        Flip flip;
        bool passed = false;
        calc_flip(&flip, &board, cell);
        board.move_board(&flip);
            if (board.is_end()) {
                board.undo_board(&flip);
                continue;
            }
            if (board.get_legal() == 0) {
                board.pass();
                passed = true;
            }
            // [score_min, score_max] is the range of the value of the board after the move, seen from the player to move there.
            // After a pass, the searched board is seen from the other player: the range and the value are negated.
            // (v7.8.3 negated the window in the opposite cases and compared the value without negation after a pass;
            //  the window was always [-64, 64] because std::min / std::max were swapped, so only the comparison was wrong.)
            int alpha = passed ? -score_max : score_min;
            int beta = passed ? -score_min : score_max;
            alpha = std::max(-SCORE_MAX, alpha - 1); // values just outside the range are also told apart
            beta = std::min(SCORE_MAX, beta + 1);
            Search_result res = ai_window_legal_searching(board, alpha, beta, level, true, 0, true, false, board.get_legal(), searching);
            int value = passed ? -res.value : res.value;
            if (*searching && res.value != SCORE_UNDEFINED && value >= score_min && value <= score_max) {
                Search_result move_res = res;
                move_res.value = value;
                move_res.policy = cell;
                moves_in_range.push_back(move_res);
            }
            if (passed) {
                board.pass();
            }
        board.undo_board(&flip);
    }
    if (!moves_in_range.empty()) {
        return moves_in_range[myrandrange(0, (int)moves_in_range.size())];
    } else {
        Search_result res;
        res.value = SCORE_UNDEFINED;
        res.policy = MOVE_UNDEFINED;
        return res;
    }
}
