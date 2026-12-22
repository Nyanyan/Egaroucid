/*
    Egaroucid Project

    Focused regression tests for GGS tournament time allocation.

    Example:
        clang++ -O2 -mtune=native -march=native -pthread -std=c++20 \
            -DIS_GGS_TOURNAMENT -DEGAROUCID_LARGE_PAGES=0 test_ggs_time_management.cpp \
            -o test_ggs_time_management.exe

    To test the 3-minute selectivity limits with this suite's original clock
    plan and without external evaluation weights, also pass -DIS_GGS_3MIN
    -DEGAROUCID_GGS3_CLOCK10S_V3=0 -DEGAROUCID_NNUE=0 -DEGAROUCID_LARGE_PAGES=0.
*/

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
// ai.hpp includes time_management.hpp after declaring the search entry points;
// include it in this order because the two engine headers are mutually linked.
#include "../../engine/ai.hpp"

namespace {

void require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_equal(uint64_t actual, uint64_t expected, const std::string &message) {
    if (actual != expected) {
        throw std::runtime_error(
            message + ": expected " + std::to_string(expected) +
            ", got " + std::to_string(actual)
        );
    }
}

void require_near(double actual, double expected, const std::string &message) {
    if (std::abs(actual - expected) > 1.0e-9) {
        throw std::runtime_error(
            message + ": expected " + std::to_string(expected) +
            ", got " + std::to_string(actual)
        );
    }
}

void test_extra_time_is_not_budgeted_for_normal_search() {
    require_near(
        TIME_MANAGEMENT_GGS_REMAINING_MOVES_EXTRA,
        0.0,
        "GGS extra time must not be added to the normal-search budget"
    );
}

void test_cap_is_continuous_at_reserve() {
    constexpr double remaining_moves = 17.0;
    constexpr uint64_t reserve = 14900ULL; // 3000 + 700 * 17
    constexpr uint64_t requested = 10000ULL;

    const uint64_t below = time_management_ggs_cap_time_limit(
        requested, reserve - 1ULL, remaining_moves
    );
    const uint64_t at = time_management_ggs_cap_time_limit(
        requested, reserve, remaining_moves
    );
    const uint64_t above = time_management_ggs_cap_time_limit(
        requested, reserve + 1ULL, remaining_moves
    );
    require(at >= below, "cap decreased at the reserve boundary");
    require(above >= at, "cap decreased immediately above the reserve boundary");
    require(above - below <= 2ULL, "reserve boundary must be continuous");
    require_equal(at, 3725ULL, "reserve boundary retains the low-time cap");

    uint64_t previous = time_management_ggs_cap_time_limit(
        requested, 10000ULL, remaining_moves
    );
    for (uint64_t remaining = 10001ULL; remaining <= 60000ULL; ++remaining) {
        const uint64_t allocation = time_management_ggs_cap_time_limit(
            requested, remaining, remaining_moves
        );
        require(allocation >= previous, "cap must be monotonic in remaining time");
        require(allocation <= requested, "cap exceeded the requested time");
        previous = allocation;
    }
}

void test_early_endgame_ramp() {
    constexpr uint64_t selected = 1482ULL;
    constexpr double ramp_start = 20000.0;
    constexpr double full = 32000.0;
    constexpr double leave = 12000.0;
    constexpr double maximum = 12000.0;

    require_equal(
        time_management_ggs_ramped_endgame_force_time(
            selected, 20000ULL, ramp_start, full, leave, maximum
        ),
        selected,
        "ramp start keeps ordinary allocation"
    );
    require_equal(
        time_management_ggs_ramped_endgame_force_time(
            selected, 24500ULL, ramp_start, full, leave, maximum
        ),
        4687ULL,
        "24.5 second regression allocation"
    );
    require_equal(
        time_management_ggs_ramped_endgame_force_time(
            selected, 32000ULL, ramp_start, full, leave, maximum
        ),
        12000ULL,
        "full ramp reaches the existing force cap"
    );
    require_equal(
        time_management_ggs_ramped_endgame_force_time(
            13000ULL, 24500ULL, ramp_start, full, leave, maximum
        ),
        13000ULL,
        "ramp never reduces a larger ordinary allocation"
    );

    const uint64_t just_below_25 = time_management_ggs_ramped_endgame_force_time(
        selected, 24999ULL, ramp_start, full, leave, maximum
    );
    const uint64_t at_25 = time_management_ggs_ramped_endgame_force_time(
        selected, 25000ULL, ramp_start, full, leave, maximum
    );
    require(at_25 >= just_below_25, "ramp must be monotonic at 25 seconds");
    require(at_25 - just_below_25 <= 2ULL, "25 second boundary must be continuous");

    for (uint64_t remaining = 20001ULL; remaining <= 50000ULL; remaining += 137ULL) {
        const uint64_t allocation = time_management_ggs_ramped_endgame_force_time(
            selected, remaining, ramp_start, full, leave, maximum
        );
        require(allocation <= maximum, "early ramp exceeded force cap");
        require(allocation <= remaining - (uint64_t)leave, "early ramp consumed safety reserve");
    }
}

void test_late_endgame_ramp() {
    const uint64_t allocation = time_management_ggs_ramped_endgame_force_time(
        1482ULL,
        24500ULL,
        20000.0,
        32000.0,
        9000.0,
        20000.0
    );
    require_equal(allocation, 5812ULL, "late ramp at 24.5 seconds");
    require(allocation <= 24500ULL - 9000ULL, "late ramp consumed safety reserve");
}

void test_match_boundary_revalidation_gate() {
    Board board;
    const std::string board_text =
        std::string(11, 'X') + std::string(10, 'O') + std::string(43, '-') + " X";
    require(board.from_str(board_text), "failed to construct 43-empty gate board");

    AI_Time_Limit_Match_Context context;
    context.has_pair_result = true;
    context.pair_value = -16;
    context.real_remaining_time_msec = 25000ULL;
    require(ai_tl_ggs_match_revalidation_gate(board, 700ULL, &context), "lower time gate");
    require(ai_tl_ggs_match_revalidation_gate(board, 1800ULL, &context), "upper time gate");
    require(!ai_tl_ggs_match_revalidation_gate(board, 699ULL, &context), "below time gate");
    require(!ai_tl_ggs_match_revalidation_gate(board, 1801ULL, &context), "above time gate");
    context.real_remaining_time_msec = 24999ULL;
    require(!ai_tl_ggs_match_revalidation_gate(board, 1000ULL, &context), "remaining-time gate");
    require(!ai_tl_ggs_match_revalidation_gate(board, 1000ULL, nullptr), "null context gate");
}

void test_match_boundary_classification() {
    require(ai_tl_ggs_crosses_match_boundary(-16, 14, 16), "loss-to-draw crossing");
    require(ai_tl_ggs_crosses_match_boundary(-16, 16, 17), "draw-to-win crossing");
    require(!ai_tl_ggs_crosses_match_boundary(-16, 14, 15), "same-outcome candidates");
    require(
        ai_tl_ggs_match_revalidation_should_switch(-16, 15, 16) ==
            (AI_TL_GGS_MATCH_REVALIDATE_SWITCH_MARGIN == 1),
        "one-disc loss-to-draw switch must follow the configured margin"
    );
    require(
        ai_tl_ggs_match_revalidation_should_switch(-16, 14, 16),
        "two-disc loss-to-draw candidate must switch"
    );
    require(ai_tl_ggs_match_boundary_precheck(-16, 14), "near-boundary precheck");
    require(!ai_tl_ggs_match_boundary_precheck(-16, 10), "far-boundary precheck");
}

void test_match_boundary_reserve_trigger() {
    AI_TL_Iteration_Diagnostics diagnostics;
    diagnostics.enable_match_revalidation = true;
    diagnostics.pair_value = -16;
    ai_tl_record_recent_policy(&diagnostics, 1);
    ai_tl_record_recent_policy(&diagnostics, 2);
    ai_tl_record_recent_policy(&diagnostics, 1);
    ai_tl_record_recent_policy(&diagnostics, 2);

    Search_result result;
    result.policy = 2;
    result.value = 14;
    result.depth = 26;
    result.probability = 74;
    require(
        ai_tl_ggs_should_hold_match_reserve(&diagnostics, result, 26, 88),
        "oscillating/incomplete boundary reserve"
    );
    require(diagnostics.policy_oscillation, "policy oscillation was not recorded");
    require(diagnostics.next_selectivity_incomplete, "incomplete selectivity was not recorded");

    AI_TL_Iteration_Diagnostics stable;
    stable.enable_match_revalidation = true;
    stable.pair_value = -16;
    for (int i = 0; i < 4; ++i) {
        ai_tl_record_recent_policy(&stable, 2);
    }
    require(
        !ai_tl_ggs_should_hold_match_reserve(&stable, result, 27, 74),
        "stable next-depth search should release reserve"
    );
}

void test_pair_outcome_exact_nws_policy() {
    require_equal(ai_tl_ggs_pair_win_target(6), -5, "strict win target from +6 exact pair value");
    require_equal(ai_tl_ggs_pair_win_target(-4), 5, "strict win target from -4 exact pair value");
    require_equal(ai_tl_ggs_pair_draw_target(6), -6, "draw target from +6 exact pair value");
    require_equal(ai_tl_ggs_pair_draw_target(-4), 4, "draw target from -4 exact pair value");

    Search_result exact;
    exact.policy = 0;
    exact.value = 6;
    exact.depth = 30;
    exact.probability = 100;
    exact.is_end_search = true;
    require(ai_search_result_has_exact_value(34, exact), "full-window 100% result is exact");
    require(ai_search_result_has_proven_lower_bound(34, exact), "an exact result is also a proven lower bound");

    AI_TL_Iteration_Diagnostics diagnostics;
    diagnostics.enable_pair_outcome_nws = true;
    Search_result selective = exact;
    selective.probability = 99;
    require(
        ai_tl_ggs_should_replace_complete_search_with_pair_outcome_nws(true, &diagnostics, selective),
        "proven pair context replaces a pending full-window complete search with outcome NWS"
    );
    require(
        !ai_tl_ggs_should_replace_complete_search_with_pair_outcome_nws(false, &diagnostics, selective),
        "a selective iteration itself is not replaced with pair-win NWS"
    );
    require(
        !ai_tl_ggs_should_replace_complete_search_with_pair_outcome_nws(true, &diagnostics, exact),
        "an already exact current result does not need pair-win NWS"
    );

    AI_TL_GGS_Early_Pair_Exact_Decision early = ai_tl_ggs_early_pair_exact_decision(
        false, true, false, &diagnostics, selective, 2000ULL, 300ULL
    );
    require(early.start, "a completed 99-percent endgame iteration starts an early exact pair probe");
    require(early.confidence_ready, "the early exact probe records its confidence trigger");
    require_equal(early.probe_budget, 900ULL, "early exact probe uses at most 45 percent of remaining time");
    require(early.fallback_reserve >= 700ULL, "early exact probe reserves time for selective fallback");

    selective.probability = 74;
    early = ai_tl_ggs_early_pair_exact_decision(
        false, true, false, &diagnostics, selective, 1000ULL, 400ULL
    );
    require(early.start, "predicted next-iteration starvation starts an early exact pair probe");
    require(early.next_iteration_at_risk, "the early exact probe records its cost trigger");

    early = ai_tl_ggs_early_pair_exact_decision(
        true, true, false, &diagnostics, selective, 2000ULL, 400ULL
    );
    require(!early.start, "an early exact pair probe is attempted at most once per move");

    early = ai_tl_ggs_early_pair_exact_decision(
        false, true, false, &diagnostics, selective, 600ULL, 200ULL
    );
    require(!early.start, "too little remaining time is left entirely to the normal search");

    exact.is_exact_lower_bound = true;
    require(!ai_search_result_has_exact_value(34, exact), "NWS lower bound is not an exact value");
    require(
        ai_search_result_has_proven_lower_bound(34, exact),
        "an NWS lower-bound proof can preserve the pair-win guarantee on later moves"
    );
}

void test_pair_outcome_nws_empty_gate() {
    AI_Time_Limit_Match_Context context;
    context.has_pair_result = true;
    context.pair_value_is_proven = true;
    context.pair_value = -4;

    Board board;
    require(
        board.from_str(std::string(35, 'X') + std::string(29, '-') + " O"),
        "failed to construct 29-empty gate board"
    );
    require(ai_tl_ggs_pair_outcome_nws_gate(board, &context), "29 empties allow pair-outcome NWS");
    require(
        board.from_str(std::string(36, 'X') + std::string(28, '-') + " O"),
        "failed to construct 28-empty gate board"
    );
    require(
        !ai_tl_ggs_pair_outcome_nws_gate(board, &context),
        "28 empties are solved exactly instead of stopping at a match proof"
    );
}

void test_pair_outcome_exact_nws_search() {
    Board board;
    require(
        board.from_str("O-XXX--O-OXXXXO-OOXOXOXOOOXOOXOOOXOOOXOOOXOOXOOOOXXXOOOOOOOOOOO- X"),
        "pair-win NWS regression board parses"
    );
    require_equal(HW2 - board.n_discs(), 6, "pair-win NWS regression empties");

    transposition_table.init();
    bool searching = true;
    AI_TL_GGS_Pair_Outcome_Proof win = ai_tl_ggs_pair_target_nws(
        board, ai_tl_ggs_pair_win_target(8), 1000ULL, false, THREAD_ID_NONE, &searching
    );
    require(win.complete, "pair-win NWS completes on the six-empty regression board");
    require(win.proved, "-6 combined with exact +8 proves a strict pair win");
    require_equal(win.target, -7, "pair-win NWS strict target");
    require(board.get_legal() & (1ULL << win.policy), "pair-win NWS returns a legal move");

    transposition_table.init();
    searching = true;
    AI_TL_GGS_Pair_Outcome_Proof no_win = ai_tl_ggs_pair_target_nws(
        board, ai_tl_ggs_pair_win_target(6), 1000ULL, false, THREAD_ID_NONE, &searching
    );
    require(no_win.complete, "pair-win NWS fail-low completes on the regression board");
    require(!no_win.proved, "-6 combined with exact +6 is only a draw, not a pair win");

    searching = true;
    AI_TL_GGS_Pair_Outcome_Proof draw = ai_tl_ggs_pair_target_nws(
        board, ai_tl_ggs_pair_draw_target(6), 1000ULL, false, THREAD_ID_NONE, &searching
    );
    require(draw.complete, "pair-draw NWS completes after pair-win NWS fail-low");
    require(draw.proved, "-6 combined with exact +6 proves a pair draw");
    require_equal(draw.target, -6, "pair-draw NWS target");

    transposition_table.init();
    searching = true;
    AI_TL_GGS_Pair_Outcome_Proof loss = ai_tl_ggs_pair_target_nws(
        board, ai_tl_ggs_pair_draw_target(4), 1000ULL, false, THREAD_ID_NONE, &searching
    );
    require(loss.complete, "pair-draw NWS fail-low completes on the regression board");
    require(!loss.proved, "-6 combined with exact +4 cannot avoid a pair loss");

    transposition_table.init();
    global_searching = true;
    searching = true;
    AI_TL_Iteration_Diagnostics draw_diagnostics;
    draw_diagnostics.enable_pair_outcome_nws = true;
    draw_diagnostics.pair_value = 6;
    Search_result draw_result;
    iterative_deepening_search_time_limit(
        board, -SCORE_MAX, SCORE_MAX, false, std::vector<Clog_result>(), board.get_legal(),
        false, THREAD_ID_NONE, &draw_result, 1000ULL, &searching, &draw_diagnostics
    );
    require(ai_search_result_has_exact_value(board.n_discs(), draw_result), "two adjacent NWS bounds prove the exact pair-draw value");
    require(!draw_result.is_exact_lower_bound, "pair-draw bracketing returns an exact value, not only a lower bound");
    require(draw_result.value + 6 >= 0, "iterative pair-draw result guarantees a nonnegative sum");

    transposition_table.init();
    global_searching = true;
    searching = true;
    AI_TL_Iteration_Diagnostics loss_diagnostics;
    loss_diagnostics.enable_pair_outcome_nws = true;
    loss_diagnostics.pair_value = 4;
    Search_result loss_result;
    iterative_deepening_search_time_limit(
        board, -SCORE_MAX, SCORE_MAX, false, std::vector<Clog_result>(), board.get_legal(),
        false, THREAD_ID_NONE, &loss_result, 1000ULL, &searching, &loss_diagnostics
    );
    require(ai_search_result_has_exact_value(board.n_discs(), loss_result), "pair-loss fallback completes a full-window search");
    require(!loss_result.is_exact_lower_bound, "pair-loss fallback returns an exact value, not a bound");
    require_equal(loss_result.value, -6, "pair-loss fallback maximizes the exact game score");
}

void test_policy_verify_timeout_fallback() {
    require(
        ai_tl_ggs_should_use_main_on_verify_timeout(
            true, false, 74, 74, false, false, SCORE_UNDEFINED, SCORE_UNDEFINED
        ),
        "first endgame iteration should replace a midgame result"
    );
    require(
        ai_tl_ggs_should_use_main_on_verify_timeout(
            true, true, 88, 74, false, false, SCORE_UNDEFINED, SCORE_UNDEFINED
        ),
        "higher-selectivity endgame iteration should replace the previous result"
    );
    require(
        ai_tl_ggs_should_use_main_on_verify_timeout(
            true, true, 88, 88, true, false, SCORE_UNDEFINED, -6
        ),
        "completed new full-window search should be usable"
    );
    require(
        !ai_tl_ggs_should_use_main_on_verify_timeout(
            true, true, 88, 88, true, true, -5, -6
        ),
        "previous fail-high must prevent the new-move fallback"
    );
    require(
        !ai_tl_ggs_should_use_main_on_verify_timeout(
            false, false, 88, 74, true, false, SCORE_UNDEFINED, -6
        ),
        "midgame timeout must not use the endgame fallback"
    );

    require(
        ai_tl_ggs_can_keep_previous_on_verify_timeout(8000ULL, 0, 1, 35),
        "short-time fallback should not depend on evaluation sign"
    );
    require(
        ai_tl_ggs_can_keep_previous_on_verify_timeout(20000ULL, 88, 34, 35),
        "strong adjacent iteration may be kept"
    );
    require(
        !ai_tl_ggs_can_keep_previous_on_verify_timeout(20000ULL, 74, 27, 35),
        "weak stale iteration must not be kept"
    );
}

void test_losing_pair_six_keeps_high_confidence_move() {
    Board board;
    const std::string board_text =
        "----------XO-O--XXXXOOX-OXOOXOX--OXXXOO-O-XXXO------X----------- X";
    require(board.from_str(board_text), "failed to construct losing pair 6 board");
    require_equal((uint64_t)(HW2 - board.n_discs()), 35ULL, "losing pair 6 empties");

    const int previous_policy = get_coord_from_chars('e', '2');
    const int current_policy = get_coord_from_chars('a', '5');
    const uint64_t legal = board.get_legal();
    std::string legal_moves;
    for (int policy = 0; policy < HW2; ++policy) {
        if (legal & (1ULL << policy)) {
            legal_moves += idx_to_coord(policy);
        }
    }
    require(
        legal & (1ULL << previous_policy),
        "e2 must be legal in losing pair 6; legal moves: " + legal_moves
    );
    require(
        legal & (1ULL << current_policy),
        "a5 must be legal in losing pair 6; legal moves: " + legal_moves
    );

    Search_result previous_result;
    previous_result.policy = previous_policy;
    previous_result.value = -19;
    previous_result.depth = 26;
    previous_result.probability = 88;
    require(
        ai_tl_ggs_should_keep_high_confidence_previous(
            35,
            27,
            MPC_74_LEVEL,
            false,
            false,
            previous_result,
            -19,
            current_policy,
            legal
        ),
        "negative evaluation must not prevent keeping pair 6 e2"
    );

    require(
        !ai_tl_ggs_should_keep_high_confidence_previous(
            35,
            27,
            MPC_74_LEVEL,
            false,
            false,
            previous_result,
            -16,
            current_policy,
            legal
        ),
        "a three-disc gain must still allow the new move"
    );
}

void test_end_boundary_reserve() {
    require_equal(
        ai_time_limit_ggs_end_boundary_reserve_time(35, true, 5000ULL, 31000ULL),
        9500ULL,
        "ambiguous 35-empty boundary gets a ramped reserve"
    );
    require_equal(
        ai_time_limit_ggs_end_boundary_reserve_time(35, false, 5000ULL, 40000ULL),
        5000ULL,
        "quiet boundary does not get a reserve"
    );
    require_equal(
        ai_time_limit_ggs_end_boundary_reserve_time(39, true, 5000ULL, 40000ULL),
        5000ULL,
        "reserve is limited to the end-search boundary"
    );
    require_equal(
        ai_time_limit_ggs_end_boundary_reserve_time(35, true, 10000ULL, 25000ULL),
        10000ULL,
        "reserve never reduces the existing allocation"
    );
}

void test_candidate_stage2_selection() {
    std::vector<Ponder_elem> moves(6);
    const double values[] = {4.0, 2.0, 0.5, -0.1, -3.0, -8.0};
    for (int i = 0; i < 6; ++i) {
        moves[i].value = values[i];
        moves[i].count = 1;
    }
    require_equal(
        (uint64_t)ai_get_values_stage2_candidate_count(moves),
        3ULL,
        "stage two keeps the top two and all moves within four discs"
    );
    moves[3].value = 0.0;
    require_equal(
        (uint64_t)ai_get_values_stage2_candidate_count(moves),
        4ULL,
        "stage two accepts at most four close candidates"
    );
    moves[1].value = -10.0;
    moves[2].value = -11.0;
    moves[3].value = -12.0;
    moves[4].value = -13.0;
    moves[5].value = -14.0;
    require_equal(
        (uint64_t)ai_get_values_stage2_candidate_count(moves),
        2ULL,
        "stage two always rechecks at least the top two"
    );
}

void test_selfplay_order_early_stop() {
    std::vector<Ponder_elem> moves(3);
    for (Ponder_elem &move: moves) {
        move.count = 1;
        move.depth = 22;
        move.mpc_level = MPC_74_LEVEL;
        move.selfplay_count = 2;
    }
    moves[0].value = 4.8;
    moves[1].value = 1.8;
    moves[2].value = 1.0;
    require(
        ai_tl_ggs_selfplay_order_status(moves, 3).confident,
        "aligned repeated top two should stop at a one-disc or larger gap"
    );
    moves[0].value = 2.5;
    moves[1].value = 2.0;
    require(
        !ai_tl_ggs_selfplay_order_status(moves, 3).confident,
        "small repeated gap remains ambiguous"
    );
    moves[0].value = 5.0;
    moves[0].selfplay_count = 1;
    moves[1].selfplay_count = 1;
    require(
        ai_tl_ggs_selfplay_order_status(moves, 3).confident,
        "one aligned pass may stop only at a 2.5-disc or larger gap"
    );
    moves[1].depth = 21;
    require(
        !ai_tl_ggs_selfplay_order_status(moves, 3).confident,
        "unaligned top two must continue"
    );
}

void test_verification_tt_bound_scope() {
    Board board;
    Search search(&board, MPC_93_LEVEL, true, false);
    search.tt_nonexact_bound_min_ply = 2;
    require(!search.can_use_tt_nonexact_bounds(), "verification root must ignore one-sided TT bounds");
    search.n_discs = search.root_n_discs + 1;
    require(!search.can_use_tt_nonexact_bounds(), "forced candidate child must ignore one-sided TT bounds");
    search.n_discs = search.root_n_discs + 2;
    require(search.can_use_tt_nonexact_bounds(), "deeper verification nodes retain TT bounds");
}

void test_early_endgame_schedule() {
#if EGAROUCID_EARLY_ENDGAME_SCHEDULE
    require(
        !ai_tl_early_endgame_decision(
            45, 29, MPC_88_LEVEL, false, true,
            5000ULL, 15000ULL, 1000ULL, 1000ULL, 500ULL, 500ULL
        ).start,
        "early endgame schedule must stay within the 38-44 empty range"
    );
    require(
        !ai_tl_early_endgame_decision(
            40, 29, MPC_88_LEVEL, false, false,
            5000ULL, 15000ULL, 1000ULL, 1000ULL, 500ULL, 500ULL
        ).start,
        "an incomplete midgame iteration must not trigger endgame search"
    );
    require(
        ai_tl_early_endgame_decision(
            40, 29, MPC_88_LEVEL, false, true,
            2000ULL, 15000ULL, 100ULL, 100ULL, 100ULL, 100ULL
        ).start,
        "29@88 must be sufficient to start selective endgame search"
    );
    require(
        !ai_tl_early_endgame_decision(
            40, 28, MPC_88_LEVEL, false, true,
            2000ULL, 15000ULL, 100ULL, 100ULL, 100ULL, 100ULL
        ).start,
        "28@88 must continue when the next midgame iteration fits the budget"
    );
    const AI_TL_Early_Endgame_Decision costly = ai_tl_early_endgame_decision(
        40, 28, MPC_88_LEVEL, false, true,
        5000ULL, 15000ULL, 2000ULL, 300ULL, 1000ULL, 100ULL
    );
    require(costly.start, "expensive next midgame iteration must reserve time for endgame");
    require_equal(costly.endgame_reserve_msec, 8250ULL, "15-second endgame reserve");
#else
    require(
        !ai_tl_early_endgame_decision(
            40, 29, MPC_88_LEVEL, false, true,
            5000ULL, 15000ULL, 1000ULL, 1000ULL, 500ULL, 500ULL
        ).start,
        "disabled early endgame schedule must never trigger"
    );
#endif
}

Board board_with_empties(int n_empties) {
    Board board;
    const int n_discs = HW2 - n_empties;
    const std::string board_text =
        std::string(n_discs / 2, 'X') + std::string(n_discs - n_discs / 2, 'O') + std::string(n_empties, '-') + " X";
    require(board.from_str(board_text), "failed to construct a board with " + std::to_string(n_empties) + " empties");
    return board;
}

void test_3min_endgame_start_limits() {
    for (int empties = 1; empties <= 60; ++empties) {
        for (int level = 0; level < N_SELECTIVITY_LEVEL; ++level) {
#if IS_GGS_3MIN
            const bool expected = level <= MPC_999_LEVEL ||
                level == (empties <= 35 ? MPC_100_LEVEL : MPC_9999_LEVEL);
#else
            const bool expected = true;
#endif
            require(ai_endgame_mpc_level_allowed(empties, level) == expected,
                    "endgame start gate at " + std::to_string(empties) +
                    " empties, MPC level " + std::to_string(level));
        }
    }

#if IS_GGS_3MIN
    Board board = board_with_empties(37);
    uint64_t legal = board.get_legal();
    require(legal != 0ULL, "blocked auxiliary-search board has a legal move");
    Ponder_elem elem;
    calc_flip(&elem.flip, &board, first_bit(&legal));
    elem.depth = 36;
    elem.mpc_level = MPC_9999_LEVEL;
    elem.is_endgame_search = true;
    elem.is_complete_search = false;
    elem.count = 7;
    elem.value = 4;
    ai_get_value_until(board, &elem, tim() + 1000ULL, THREAD_ID_NONE);
    require_equal(elem.count, 7, "candidate search must not start forbidden MPC100% at 36 empties");
    require_equal(elem.mpc_level, MPC_9999_LEVEL, "candidate keeps its permitted 99.99-percent result");

    board = board_with_empties(36);
    AI_Time_Limit_Match_Context context;
    context.has_pair_result = true;
    context.pair_value_is_proven = true;
    context.pair_value = -4;
    require(!ai_tl_ggs_pair_outcome_nws_gate(board, &context),
            "pair context must not enable exact search at 36 empties");
    bool searching = true;
    const auto proof = ai_tl_ggs_pair_target_nws(board, 0, 1000ULL, false, THREAD_ID_NONE, &searching);
    require(!proof.complete && proof.nodes == 0 && proof.elapsed == 0,
            "direct pair-outcome search must not bypass the exact-search gate");
    require(searching, "blocked pair-outcome search must preserve caller cancellation state");
#endif
}

void test_ggs_plan_phases() {
    require(time_management_ggs_phase(50) == Time_management_ggs_phase::opening, "50 empties is opening");
    require(time_management_ggs_phase(47) == Time_management_ggs_phase::opening, "47 empties is opening");
    require(time_management_ggs_phase(46) == Time_management_ggs_phase::midgame, "46 empties is midgame");
    require(time_management_ggs_phase(37) == Time_management_ggs_phase::midgame, "37 empties is midgame");
    require(time_management_ggs_phase(36) == Time_management_ggs_phase::early_endgame, "36 empties is early endgame");
    require(time_management_ggs_phase(35) == Time_management_ggs_phase::early_endgame, "35 empties is early endgame");
    require(time_management_ggs_phase(34) == Time_management_ggs_phase::pre_complete, "34 empties is pre-complete");
    require(time_management_ggs_phase(29) == Time_management_ggs_phase::pre_complete, "29 empties is pre-complete");
    require(time_management_ggs_phase(28) == Time_management_ggs_phase::late, "28 empties is late");
}

#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
void test_ggs3_clock_plan() {
    require_equal((uint64_t)time_management_ggs_plan_weight(32), 1100ULL, "3-minute weight at 32 empties");
    for (int start : {49, 50}) {
        uint64_t total = 0;
        for (int e = start; e >= 29; e -= 2) {
            total += (uint64_t)time_management_ggs_plan_weight(e);
            for (uint64_t clock : {3000ULL, 10000ULL, 60000ULL, 180000ULL}) {
                const auto plan = time_management_ggs_make_plan(e, clock);
                require(plan.share_msec > 0 && plan.share_msec <= plan.clock10s_v3_cap, "3-minute move cap");
                require_equal(time_management_ggs_apply_plan(plan, 1000ULL, false), plan.share_msec,
                              "3-minute allocation uses the planned share");
            }
        }
        require_equal(total, 167000ULL, "3-minute nominal budget");
    }
    require_equal(time_management_ggs_make_plan(35, 20000ULL).share_msec, 10350ULL,
                  "3-minute first exact turn keeps its reserve");
    require_equal(time_management_ggs_make_plan(28, 20000ULL).share_msec, 0ULL, "late moves are not planned");
}
#else
void test_ggs_plan_shares() {
    require_equal((uint64_t)TIME_MANAGEMENT_GGS_PLAN_EARLY_ENDGAME_WEIGHT, 7000ULL, "early endgame weight");
    require_equal((uint64_t)time_management_ggs_plan_weight(32), 2500ULL, "32 empties weight");
    require_equal((uint64_t)time_management_ggs_plan_weight(31), 2500ULL, "31 empties weight");
#if IS_GGS_3MIN
    // The 3:00 profile reserves less for the last planned move (30 or 29).
    require_equal((uint64_t)time_management_ggs_plan_weight(30), 1000ULL, "30 empties weight");
    require_equal((uint64_t)time_management_ggs_plan_weight(29), 1000ULL, "29 empties weight");
    // 50, 48, ..., 30: 11 planned own moves, weights 6600 + 4400 + 5 * 4000 + 7000 + 2 * 2500 + 1000.
    require_equal(time_management_ggs_make_plan(50, 56500ULL).share_msec, 7785ULL, "first move share of a fresh 1:00 clock");
    // 40, 38 midgame, 36 early endgame, 34, 32, 30 pre-complete.
    require_equal(time_management_ggs_make_plan(40, 33000ULL).share_msec, 5504ULL, "midgame share");
    require_equal(time_management_ggs_make_plan(36, 18400ULL).share_msec, 7807ULL, "early endgame share");
    require_equal(time_management_ggs_make_plan(33, 10100ULL).share_msec, 2625ULL, "pre-complete share");
#else
    require_equal((uint64_t)time_management_ggs_plan_weight(30), 2500ULL, "30 empties weight");
    require_equal((uint64_t)time_management_ggs_plan_weight(29), 2500ULL, "29 empties weight");
    // 50, 48, ..., 30: 11 planned own moves, weights 6600 + 4400 + 5 * 4000 + 7000 + 3 * 2500.
    require_equal(time_management_ggs_make_plan(50, 56500ULL).share_msec, 7528ULL, "first move share of a fresh 1:00 clock");
    // 40, 38 midgame, 36 early endgame, 34, 32, 30 pre-complete.
    require_equal(time_management_ggs_make_plan(40, 33000ULL).share_msec, 5137ULL, "midgame share");
    require_equal(time_management_ggs_make_plan(36, 18400ULL).share_msec, 7000ULL, "early endgame share");
    require_equal(time_management_ggs_make_plan(33, 10100ULL).share_msec, 2100ULL, "pre-complete share");
#endif
    // The last planned move gets all of the plan whatever its weight.
    require_equal(time_management_ggs_make_plan(30, 20000ULL).share_msec, 16400ULL, "last planned move share");
    require_equal(time_management_ggs_make_plan(29, 20000ULL).share_msec, 16400ULL, "last planned move share");
    require_equal(time_management_ggs_make_plan(28, 30000ULL).share_msec, 0ULL, "late moves are not planned");
    require_equal(time_management_ggs_make_plan(33, 3700ULL).share_msec, 0ULL, "no share below the planned reserves");

    uint64_t previous = 0ULL;
    for (uint64_t remaining = 0ULL; remaining <= 60000ULL; remaining += 250ULL) {
        const uint64_t share = time_management_ggs_make_plan(42, remaining).share_msec;
        require(share >= previous, "share must be monotonic in remaining time");
        previous = share;
    }
}

void test_ggs_plan_keeps_late_reserve() {
    // Spending every share plus the planned overhead leaves exactly the late
    // reserve when the late endgame starts.
    for (int first = 49; first <= 50; ++first) {
        for (double remaining = 30000.0; remaining <= 300000.0; remaining += 15000.0) {
            double clock = remaining;
            for (int n_empties = first; n_empties >= TIME_MANAGEMENT_GGS_PLAN_PRE_COMPLETE_MIN_N_EMPTY; n_empties -= 2) {
                clock -= (double)time_management_ggs_make_plan(n_empties, (uint64_t)clock).share_msec;
                clock -= TIME_MANAGEMENT_GGS_PLAN_MOVE_OVERHEAD_MSEC;
            }
            require(
                std::abs(clock - TIME_MANAGEMENT_GGS_PLAN_LATE_RESERVE_MSEC) < 20.0,
                "late reserve must remain after the planned moves (start " + std::to_string(first) +
                    ", clock " + std::to_string(remaining) + ", left " + std::to_string(clock) + ")"
            );
        }
    }
}

void test_ggs_plan_application() {
    Time_management_ggs_plan plan;
    plan.phase = Time_management_ggs_phase::opening;
    plan.share_msec = 5000ULL;
    require_equal(time_management_ggs_apply_plan(plan, 7000ULL, false), 5000ULL, "opening allocation is capped by its share");
    require_equal(time_management_ggs_apply_plan(plan, 3000ULL, false), 3000ULL, "opening keeps a smaller own allocation");
    require_equal(time_management_ggs_plan_move_cap(plan, 3000ULL), 5000ULL, "opening boosts may fill the share");
    plan.phase = Time_management_ggs_phase::midgame;
    require_equal(time_management_ggs_apply_plan(plan, 1400ULL, false), 5000ULL, "midgame searches for its share");
    require_equal(time_management_ggs_apply_plan(plan, 6000ULL, false), 6000ULL, "the plan never reduces a later-phase allocation");
    require_equal(time_management_ggs_plan_move_cap(plan, 6000ULL), 6000ULL, "move cap keeps a larger allocation");
    plan.share_msec = 0ULL;
    require_equal(time_management_ggs_apply_plan(plan, 1400ULL, false), 1400ULL, "no share keeps the ordinary allocation");
    require_equal(time_management_ggs_plan_move_cap(plan, 1400ULL), 0ULL, "no share means no move cap");
    plan.phase = Time_management_ggs_phase::late;
    plan.share_msec = 5000ULL;
    require_equal(time_management_ggs_apply_plan(plan, 800ULL, false), 800ULL, "late moves keep the ordinary allocation");
}

#endif

void test_ggs_plan_ambiguity_probe_skip() {
    Time_management_ggs_plan plan;
    plan.share_msec = 5000ULL;
    for (const Time_management_ggs_phase phase: {
        Time_management_ggs_phase::midgame,
        Time_management_ggs_phase::early_endgame,
        Time_management_ggs_phase::pre_complete
    }) {
        plan.phase = phase;
        for (const uint64_t time_limit: {1400ULL, 5000ULL, 6000ULL}) {
            const uint64_t planned = time_management_ggs_apply_plan(plan, time_limit, false);
            require_equal(time_management_ggs_plan_move_cap(plan, planned), planned, "after the opening the move cap leaves no room for a boost");
        }
    }
    plan.phase = Time_management_ggs_phase::opening;
    require(!ai_time_limit_ggs_plan_skips_ambiguity_probe(plan, 50), "the opening keeps the probe");
    plan.phase = Time_management_ggs_phase::midgame;
    require(ai_time_limit_ggs_plan_skips_ambiguity_probe(plan, 40), "the midgame skips the probe");
    plan.phase = Time_management_ggs_phase::early_endgame;
    require(
        ai_time_limit_ggs_plan_skips_ambiguity_probe(plan, 36) == !AI_TL_GGS_SELFPLAY_RESOLVE_ENABLED,
        "36 empties keep the probe only for the selfplay resolver"
    );
    require(ai_time_limit_ggs_plan_skips_ambiguity_probe(plan, 35), "35 empties skip the probe");
    plan.phase = Time_management_ggs_phase::pre_complete;
    require(ai_time_limit_ggs_plan_skips_ambiguity_probe(plan, 34), "34 empties skip the probe");
    require(ai_time_limit_ggs_plan_skips_ambiguity_probe(plan, 29), "29 empties skip the probe");
    plan.share_msec = 0ULL;
    require(!ai_time_limit_ggs_plan_skips_ambiguity_probe(plan, 33), "without a share the boost can add time, so the probe stays");
}

void test_ggs_plan_time_limits() {
    require(
        calc_time_limit_ply(board_with_empties(40), 33000ULL, false) >= time_management_ggs_make_plan(40, 33000ULL).share_msec,
        "midgame limit reaches its share"
    );
    require(
        calc_time_limit_ply(board_with_empties(36), 24000ULL, false) >= time_management_ggs_make_plan(36, 24000ULL).share_msec,
        "early endgame limit reaches its share"
    );
    require(
        calc_time_limit_ply(board_with_empties(33), 15000ULL, false) >= time_management_ggs_make_plan(33, 15000ULL).share_msec,
        "pre-complete limit reaches its share"
    );
    require(
        calc_time_limit_ply(board_with_empties(50), 56500ULL, false) <= time_management_ggs_make_plan(50, 56500ULL).share_msec,
        "first move stays within its share"
    );
}

void test_time_limit_grows_with_remaining_time() {
    // The remaining-time offset used to be subtracted in full just above its
    // threshold, so a 28-empty move got 0.27 s with 4 s left but 0.012 s with
    // 5 s left. The opening is skipped: its limits only dip at about 4.6 s
    // left, where the first plan share appears.
    for (int n_empties = 1; n_empties <= 46; ++n_empties) {
        const Board board = board_with_empties(n_empties);
        uint64_t previous = 0ULL;
        for (uint64_t remaining = 100ULL; remaining <= 60000ULL; remaining += 50ULL) {
            const uint64_t time_limit = calc_time_limit_ply(board, remaining, false);
            require(
                time_limit + 1ULL >= previous,
                "time limit must not shrink with more time left (" + std::to_string(n_empties) +
                    " empties, " + std::to_string(remaining) + " ms left, " +
                    std::to_string(previous) + " -> " + std::to_string(time_limit) + " ms)"
            );
            previous = time_limit;
        }
    }
}

void test_ybwc_end_split_depth() {
    require_equal(
        ybwc_end_split_min_depth(MPC_100_LEVEL),
        YBWC_END_SPLIT_MIN_DEPTH,
        "exact endgame YBWC split depth"
    );
    require_equal(
        ybwc_end_split_min_depth(MPC_74_LEVEL),
        YBWC_SELECTIVE_END_SPLIT_MIN_DEPTH,
        "74-percent endgame YBWC split depth"
    );
    require_equal(
        ybwc_end_split_min_depth(MPC_88_LEVEL),
        YBWC_END_SPLIT_MIN_DEPTH,
        "higher-selectivity endgame YBWC split depth"
    );
    require(
        ybwc_can_split_child(MPC_74_LEVEL, YBWC_MID_SPLIT_MIN_DEPTH, false),
        "midgame split gate must allow its minimum child depth"
    );
    require(
        !ybwc_can_split_child(MPC_74_LEVEL, YBWC_MID_SPLIT_MIN_DEPTH - 1, false),
        "midgame split gate must reject a shallower child depth"
    );
#if YBWC_ENFORCE_SELECTIVE_END_SPLIT_MIN_DEPTH
    require(
        !ybwc_can_split_child(MPC_74_LEVEL, YBWC_SELECTIVE_END_SPLIT_MIN_DEPTH - 1, true),
        "candidate must reject a 74-percent endgame split below the selective floor"
    );
#else
    require(
        ybwc_can_split_child(MPC_74_LEVEL, YBWC_END_SPLIT_MIN_DEPTH, true),
        "control must preserve the established parent-side split floor"
    );
#endif
    require(
        ybwc_can_split_child(MPC_100_LEVEL, YBWC_END_SPLIT_MIN_DEPTH, true),
        "exact endgame split gate must retain its minimum child depth"
    );
}

} // namespace

int main(int argc, char **argv) {
    try {
        bit_init();
        mobility_init();
        flip_init();
        last_flip_init();
        endsearch_init();
        move_ordering_init();
        require(transposition_table.resize(10), "test transposition table allocation");
        hash_init_rand(10);
        global_hash_level = 10;
#if USE_CRC32C_HASH
        global_hash_bit_mask = (1U << global_hash_level) - 1;
#endif
        stability_init();
#ifdef EGAROUCID_NNUE
        // The pair-outcome probes also evaluate positions. Run from the checkout
        // root or supply the resource directory as the first argument.
        const std::string resources = argc > 1 ? argv[1] : "bin/resources";
        require(evaluate_init(resources + "/eval.egev2", resources + "/eval_move_ordering_end.egev", false),
                "initialize the search evaluation");
#endif
        test_cap_is_continuous_at_reserve();
        test_extra_time_is_not_budgeted_for_normal_search();
        test_pair_outcome_exact_nws_policy();
        test_pair_outcome_nws_empty_gate();
        test_pair_outcome_exact_nws_search();
        test_early_endgame_ramp();
        test_late_endgame_ramp();
        test_match_boundary_revalidation_gate();
        test_match_boundary_classification();
        test_match_boundary_reserve_trigger();
        test_policy_verify_timeout_fallback();
        test_losing_pair_six_keeps_high_confidence_move();
        test_end_boundary_reserve();
        test_candidate_stage2_selection();
        test_selfplay_order_early_stop();
        test_verification_tt_bound_scope();
        test_early_endgame_schedule();
        test_ybwc_end_split_depth();
        test_3min_endgame_start_limits();
        test_ggs_plan_phases();
#if EGAROUCID_GGS3_CLOCK10S_V3_ENABLED
        test_ggs3_clock_plan();
#else
        test_ggs_plan_shares();
        test_ggs_plan_keeps_late_reserve();
        test_ggs_plan_application();
#endif
        test_ggs_plan_ambiguity_probe_skip();
        test_ggs_plan_time_limits();
        test_time_limit_grows_with_remaining_time();
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << std::endl;
        return 1;
    }
    std::cout << "GGS time-management tests passed" << std::endl;
    return 0;
}
