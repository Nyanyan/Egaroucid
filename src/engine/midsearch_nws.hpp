/*
    Egaroucid Project

    @file midsearch_nws.hpp
        Search midgame with NWS (Null Window Search)
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

#pragma once
#include <iostream>
#include <algorithm>
#include <vector>
#include <future>
#include "setting.hpp"
#include "common.hpp"
#include "board.hpp"
#include "evaluate.hpp"
#include "search.hpp"
#include "transposition_table.hpp"
#include "transposition_cutoff.hpp"
#include "endsearch.hpp"
#include "move_ordering.hpp"
#include "mo_stats.hpp"
#include "multi_probcut.hpp"
#include "thread_pool.hpp"
#include "ybwc_split_policy.hpp"
#include "ybwc.hpp"
#include "util.hpp"
#include "stability_cutoff.hpp"

// Search the second TT move before ordering/splitting: 0 = off, 1 = endgame,
// 2 = endgame and its MPC probes. Ordinary midgame searches are unchanged.
#ifndef EGAROUCID_END_TT2_MODE
    #define EGAROUCID_END_TT2_MODE 0
#endif
static_assert(0 <= EGAROUCID_END_TT2_MODE && EGAROUCID_END_TT2_MODE <= 2);

inline bool mpc_mid(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, const Search_cancellation_context &cancellation);
inline bool mpc_mid(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, Nws_node_hint node_hint, const Search_cancellation_context &cancellation);
inline bool mpc_end(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, const Search_cancellation_context &cancellation);
inline bool mpc_mid(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, bool* searching);
inline bool mpc_mid(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, Nws_node_hint node_hint, bool* searching);
inline bool mpc_end(Search* search, int alpha, int beta, int depth, uint64_t legal, int* v, bool* searching);

#if defined(EGAROUCID_TEST_MIDSEARCH_NWS_CANCELLATION)
using Midsearch_nws_after_pass_test_hook = void (*)(bool*);
inline Midsearch_nws_after_pass_test_hook midsearch_nws_after_pass_test_hook = nullptr;
using Midsearch_nws_after_eval1_test_hook = void (*)(bool*);
inline Midsearch_nws_after_eval1_test_hook midsearch_nws_after_eval1_test_hook = nullptr;
#endif

/*
    @brief Get a value with last move with Nega-Alpha algorithm (NWS)

    No move ordering. Just search it.

    @param search               search information
    @param alpha                alpha value (beta value is alpha + 1)
    @param node_hint            pass state and optional cached static evaluation
    @param legal                for use of previously calculated legal bitboard
    @return the value
*/
inline int nega_alpha_eval1_nws(Search *search, int alpha, const Nws_node_hint node_hint, uint64_t legal) {
    EGAROUCID_COUNT_SEARCH_NODE(search);
    ALL_SPLIT_COUNT_NWS_VISIT();
#if USE_SEARCH_STATISTICS
    ++search->n_nodes_discs[search->n_discs];
#endif
    int v = -SEARCH_SCORE_INF;
    if (legal == LEGAL_UNDEFINED) {
        legal = search->board.get_legal();
    }
    if (legal == 0ULL) {
        if (node_hint.is_after_pass()) {
            return search_score_from_disc(end_evaluate(&search->board));
        }
        search->pass();
            v = -nega_alpha_eval1_nws(search, -alpha - 1, Nws_node_hint::after_pass(), LEGAL_UNDEFINED);
        search->pass();
        return v;
    }
    int g;
    Flip flip;
    for (int i = 0; i < N_STATIC_CELL_PRIORITY; ++i) {
        uint64_t l = legal & static_cell_priority[i];
        for (uint_fast8_t cell = first_bit(&l); l; cell = next_bit(&l)) {
            calc_flip(&flip, &search->board, cell);
            search->move(&flip);
                EGAROUCID_COUNT_SEARCH_NODE(search);
                ALL_SPLIT_COUNT_NWS_VISIT();
                g = mid_evaluate_for_search_nws_leaf(search, alpha);
            search->undo(&flip);
            if (v < g) {
                if (alpha < g) {
                    return g;
                }
                v = g;
            }
        }
    }
    // for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
    //     calc_flip(&flip, &search->board, cell);
    //     search->move(&flip);
    //         ++search->n_nodes;
    //         g = -mid_evaluate_diff(search);
    //     search->undo(&flip);
    //     ++search->n_nodes;
    //     if (v < g) {
    //         if (alpha < g) {
    //             return g;
    //         }
    //         v = g;
    //     }
    // }
    return v;
}



int nega_alpha_eval2_nws(Search *search, int alpha, const Nws_node_hint node_hint, uint64_t legal, bool *searching) {
    if (!global_searching || !search_cancellation_load(searching)) {
        return SEARCH_SCORE_UNDEFINED;
    }
    EGAROUCID_COUNT_SEARCH_NODE(search);
    ALL_SPLIT_COUNT_NWS_VISIT();
#if USE_SEARCH_STATISTICS
    ++search->n_nodes_discs[search->n_discs];
#endif
    if (legal == LEGAL_UNDEFINED) {
        legal = search->board.get_legal();
    }
    int v = -SEARCH_SCORE_INF;
    if (legal == 0ULL) {
        if (node_hint.is_after_pass()) {
            return search_score_from_disc(end_evaluate(&search->board));
        }
        search->pass();
#if defined(EGAROUCID_TEST_MIDSEARCH_NWS_CANCELLATION)
            if (midsearch_nws_after_pass_test_hook != nullptr) {
                midsearch_nws_after_pass_test_hook(searching);
            }
#endif
            const int child_value = nega_alpha_eval2_nws(search, -alpha - 1, Nws_node_hint::after_pass(), LEGAL_UNDEFINED, searching);
        search->pass();
        return child_value == SEARCH_SCORE_UNDEFINED ? SEARCH_SCORE_UNDEFINED : -child_value;
    }
    uint32_t hash_code = search->board.hash();
    transposition_table.prefetch(hash_code);
    uint_fast8_t moves[N_TRANSPOSITION_MOVES] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
    if (transposition_cutoff_nws(search, hash_code, 2, alpha, &v, moves)) {
        return v;
    }
    int best_move = MOVE_UNDEFINED;
    int g;
    Flip flip;
    for (int i = 0; i < N_TRANSPOSITION_MOVES; ++i) {
        if (moves[i] != MOVE_UNDEFINED) {
            calc_flip(&flip, &search->board, moves[i]);
            search->move(&flip);
                g = -nega_alpha_eval1_nws(search, -alpha - 1, Nws_node_hint::no_static_eval(), LEGAL_UNDEFINED);
            search->undo(&flip);
#if defined(EGAROUCID_TEST_MIDSEARCH_NWS_CANCELLATION)
            if (midsearch_nws_after_eval1_test_hook != nullptr) {
                midsearch_nws_after_eval1_test_hook(searching);
            }
#endif
            if (!search_cancellation_load(searching)) {
                return SEARCH_SCORE_UNDEFINED;
            }
            legal ^= 1ULL << moves[i];
            if (v < g) {
                v = g;
                best_move = moves[i];
                if (alpha < g) {
                    break;
                }
            }
        }
    }
    for (int i = 0; i < N_STATIC_CELL_PRIORITY && v <= alpha; ++i) {
        uint64_t l = legal & static_cell_priority[i];
        for (uint_fast8_t cell = first_bit(&l); l; cell = next_bit(&l)) {
            calc_flip(&flip, &search->board, cell);
            search->move(&flip);
                g = -nega_alpha_eval1_nws(search, -alpha - 1, Nws_node_hint::no_static_eval(), LEGAL_UNDEFINED);
            search->undo(&flip);
#if defined(EGAROUCID_TEST_MIDSEARCH_NWS_CANCELLATION)
            if (midsearch_nws_after_eval1_test_hook != nullptr) {
                midsearch_nws_after_eval1_test_hook(searching);
            }
#endif
            if (!search_cancellation_load(searching)) {
                return SEARCH_SCORE_UNDEFINED;
            }
            if (v < g) {
                v = g;
                best_move = cell;
                if (alpha < g) {
                    break;
                }
            }
        }
    }
    // if (*searching && global_searching) {
    //     transposition_table.reg(search, hash_code, 2, alpha, alpha + 1, v, best_move);
    // }
    return v;
}


/*
    @brief Get a value with given depth with Nega-Alpha algorithm (NWS)

    Search with move ordering for midgame NWS (no YBWC)

    @param search               search information
    @param alpha                alpha value (beta value is alpha + 1)
    @param depth                remaining depth
    @param node_hint            pass state and optional cached static evaluation
    @param legal                for use of previously calculated legal bitboard
    @param searching            flag for terminating this search
    @return the value
*/
int nega_alpha_ordering_nws_simple(Search *search, int alpha, const int depth, const Nws_node_hint node_hint, uint64_t legal, bool *searching) {
    const uint64_t tt_first_n_nodes = search->n_nodes;
    if (depth == 2) {
        return nega_alpha_eval2_nws(search, alpha, node_hint, legal, searching);
    }
    if (!global_searching || !search_cancellation_load(searching)) {
        return SEARCH_SCORE_UNDEFINED;
    }
    if (depth == 1) {
        return nega_alpha_eval1_nws(search, alpha, node_hint, legal);
    }
    if (depth == 0) {
        EGAROUCID_COUNT_SEARCH_NODE(search);
        ALL_SPLIT_COUNT_NWS_VISIT();
        return mid_evaluate_for_search_near(search, alpha, Nnue_lazy_site::depth0);
    }
    MO_STATS_FRAME(search, depth, 0, alpha + 1);
    EGAROUCID_COUNT_SEARCH_NODE(search);
    ALL_SPLIT_COUNT_NWS_VISIT();
#if USE_SEARCH_STATISTICS
    ++search->n_nodes_discs[search->n_discs];
#endif
    if (legal == LEGAL_UNDEFINED) {
        legal = search->board.get_legal();
    }
    int v = -SEARCH_SCORE_INF;
    if (legal == 0ULL) {
        if (node_hint.is_after_pass()) {
            return MO_STATS_RESULT(search_score_from_disc(end_evaluate(&search->board)));
        }
        search->pass();
#if defined(EGAROUCID_TEST_MIDSEARCH_NWS_CANCELLATION)
            if (midsearch_nws_after_pass_test_hook != nullptr) {
                midsearch_nws_after_pass_test_hook(searching);
            }
#endif
            const int child_value = nega_alpha_ordering_nws_simple(search, -alpha - 1, depth, Nws_node_hint::after_pass(), LEGAL_UNDEFINED, searching);
        search->pass();
        return MO_STATS_RESULT(child_value == SEARCH_SCORE_UNDEFINED ? SEARCH_SCORE_UNDEFINED : -child_value);
    }
    uint32_t hash_code = search->board.hash();
    transposition_table.prefetch(hash_code);
    uint_fast8_t moves[N_TRANSPOSITION_MOVES] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
    if (transposition_cutoff_nws(search, hash_code, depth, alpha, &v, moves)) {
        return MO_STATS_RESULT(v);
    }
#if USE_MID_MPC && MID_MPC_MIN_DEPTH <= MID_SIMPLE_ORDERING_DEPTH
    if (search->mpc_level < MPC_100_LEVEL && depth >= USE_MPC_MIN_DEPTH) {
        if (mpc_mid(search, alpha, alpha + 1, depth, legal, &v, node_hint, searching)) {
            return MO_STATS_RESULT(v);
        }
    }
#endif
    int best_move = MOVE_UNDEFINED;
    int g;
    const int canput = pop_count_ull(legal);
    Flip_value move_list[MAX_N_BRANCHES];
    // std::vector<Flip_value> move_list(canput);
    int idx = 0;
    int tt_moves_idx0 = -1;
    // int tt_moves_idx1 = -1;
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        calc_flip_value(&move_list[idx], &search->board, cell);
        if (move_list[idx].flip.flip == search->board.opponent) {
            return MO_STATS_RESULT(SEARCH_SCORE_MAX);
        }
        if (cell == moves[0]) {
            tt_moves_idx0 = idx;
        }
        // else if (cell == moves[1]) {
        //     tt_moves_idx1 = idx;
        // }
        ++idx;
    }
#if USE_MID_ETC && MID_ETC_DEPTH_NWS <= MID_SIMPLE_ORDERING_DEPTH
    int n_etc_done = 0;
    if (depth >= MID_ETC_DEPTH_NWS) {
        if (etc_nws(search, move_list, canput, depth, alpha, &v, &n_etc_done)) {
            return MO_STATS_RESULT(v);
        }
    }
#endif
    MO_STATS_PREPARE(move_list, canput, moves);
    if (tt_moves_idx0 != -1 && move_list[tt_moves_idx0].flip.flip) {
        MO_STATS_BEFORE();
        search->move(&move_list[tt_moves_idx0].flip);
            const int child_value = nega_alpha_ordering_nws_simple(search, -alpha - 1, depth - 1, Nws_node_hint::no_static_eval(), move_list[tt_moves_idx0].n_legal, searching);
        search->undo(&move_list[tt_moves_idx0].flip);
        if (child_value == SEARCH_SCORE_UNDEFINED) {
            return MO_STATS_RESULT(SEARCH_SCORE_UNDEFINED);
        }
        g = -child_value;
        MO_STATS_AFTER(move_list[tt_moves_idx0].flip.pos, g);
        if (v < g) {
            v = g;
            best_move = move_list[tt_moves_idx0].flip.pos;
        }
        move_list[tt_moves_idx0].flip.flip = 0;
        move_list[tt_moves_idx0].value = -INF;
    }
    // if (tt_moves_idx1 != -1 && move_list[tt_moves_idx1].flip.flip && v <= alpha) {
    //     search->move(&move_list[tt_moves_idx1].flip);
    //         g = -nega_alpha_ordering_nws_simple(search, -alpha - 1, depth - 1, false, move_list[tt_moves_idx1].n_legal, searching);
    //     search->undo(&move_list[tt_moves_idx1].flip);
    //     if (v < g) {
    //         v = g;
    //         best_move = move_list[tt_moves_idx1].flip.pos;
    //     }
    //     move_list[tt_moves_idx1].flip.flip = 0;
    //     move_list[tt_moves_idx1].value = -INF;
    // }
    if (v <= alpha) {
        move_list_evaluate_nws(search, move_list, canput, moves, depth, alpha, false, searching);
        MO_STATS_SCORED(move_list, canput);
#if USE_MID_ETC && MID_ETC_DEPTH_NWS <= MID_SIMPLE_ORDERING_DEPTH
        for (int move_idx = 0; move_idx < canput - n_etc_done; ++move_idx) {
#else
        for (int move_idx = 0; move_idx < canput; ++move_idx) {
#endif
            swap_next_best_move(move_list, move_idx, canput);
#if USE_MID_ETC && MID_ETC_DEPTH_NWS <= MID_SIMPLE_ORDERING_DEPTH
            if (move_list[move_idx].flip.flip == 0) {
                break;
            }
#endif
            MO_STATS_BEFORE();
            search->move(&move_list[move_idx].flip);
                const int child_value = nega_alpha_ordering_nws_simple(search, -alpha - 1, depth - 1, Nws_node_hint::from_optional_static_eval(move_list[move_idx].static_eval), move_list[move_idx].n_legal, searching);
            search->undo(&move_list[move_idx].flip);
            if (child_value == SEARCH_SCORE_UNDEFINED) {
                return MO_STATS_RESULT(SEARCH_SCORE_UNDEFINED);
            }
            g = -child_value;
            MO_STATS_AFTER(move_list[move_idx].flip.pos, g);
            if (v < g) {
                v = g;
                best_move = move_list[move_idx].flip.pos;
                if (alpha < v) {
#if USE_KILLER_MOVE_MO && USE_KILLER_MOVE_NWS_MO
                    search->update_heuristics_on_cutoff(move_list[move_idx].flip.pos, depth);
#endif
                    break;
                }
            }
        }
    }
    if (
#if !USE_DIM0_ONLY_EVALUATION
        !search->use_dim0_mpc_eval &&
#endif
        search_cancellation_load(searching) && global_searching
    ) {
        transposition_table.reg(search, hash_code, depth, alpha, alpha + 1, v, best_move, search->n_nodes - tt_first_n_nodes);
    }
    return MO_STATS_RESULT(v);
}


#if USE_END_NWS_SEARCH_ORDERING
inline bool use_end_nws_search_ordering(const Search *search, int depth) {
    return depth >= (search->mpc_level <= END_NWS_SEARCH_ORDERING_MAX_MPC_LEVEL ? END_NWS_SEARCH_ORDERING_MIN_DEPTH : END_NWS_SEARCH_ORDERING_EXACT_MIN_DEPTH);
}

/*
    @brief Evaluate all legal moves for deep endgame NWS with shallow searches

    Like Edax's movelist_evaluate, each move is scored by the opponent's
    mobility and a shallow midgame search whose depth grows with the remaining
    depth.  The shallow searches do not use MPC.

    @param search               search information
    @param move_list            list of moves
    @param canput               number of legal moves
    @param moves                list of moves in transposition table
    @param depth                remaining depth (number of empties)
    @param alpha                alpha value (beta = alpha + 1)
    @param cancellation         linked flags for terminating this search
*/
inline void move_list_evaluate_end_nws_search(Search *search, Flip_value move_list[], int canput, uint_fast8_t moves[], int depth, int alpha, const Search_cancellation_context &cancellation) {
    if (canput <= 1) {
        return;
    }
    int sort_depth = (depth - 15) / 3;
    if (depth >= 27) {
        ++sort_depth;
    }
    sort_depth = std::max(1, std::min(6, sort_depth));
    const int w_value = sort_depth >= 3 ? W_END_NWS_SEARCH_VALUE : W_END_NWS_SEARCH_VALUE / 2;
    const int sort_alpha = std::max(-SEARCH_SCORE_MAX, alpha - END_NWS_SEARCH_ORDERING_ALPHA_OFFSET);
    const uint_fast8_t saved_mpc_level = search->mpc_level;
    search->mpc_level = MPC_100_LEVEL;
    Move_ordering_eval_scope evaluation_scope(*search, sort_depth, true);
    for (int i = 0; i < canput; ++i) {
        Flip_value *flip_value = &move_list[i];
        if (!flip_value->flip.flip) {
            continue;
        }
        if (flip_value->flip.pos == moves[0]) {
            flip_value->value = W_1ST_MOVE;
            continue;
        }
        if (flip_value->flip.pos == moves[1]) {
            flip_value->value = W_2ND_MOVE;
            continue;
        }
        flip_value->value = 0;
        search->move(&flip_value->flip);
            flip_value->n_legal = search->board.get_legal();
            flip_value->value += (MO_OFFSET_L_PM - get_n_moves_cornerX2(flip_value->n_legal)) * W_END_NWS_MOBILITY;
            int child_value = nega_scout_node(search, -SEARCH_SCORE_MAX, -sort_alpha, sort_depth, false, flip_value->n_legal, false, SEARCH_NODE_NONPV, cancellation);
            if (child_value == SEARCH_SCORE_UNDEFINED) {
                child_value = 0;
            }
            flip_value->value += (SEARCH_SCORE_MAX - child_value) * w_value / SEARCH_SCORE_SCALE;
        search->undo(&flip_value->flip);
    }
    search->mpc_level = saved_mpc_level;
}
#endif

/*
    @brief Get a value with given depth with Nega-Alpha algorithm (NWS)

    Search with move ordering for midgame NWS
    Parallel search (YBWC: Young Brothers Wait Concept) used.

    @param search               search information
    @param alpha                alpha value (beta value is alpha + 1)
    @param depth                remaining depth
    @param node_hint            pass state and optional cached static evaluation
    @param legal                for use of previously calculated legal bitboard
    @param is_end_search        search till the end?
    @param cancellation         linked flags for terminating this search
    @return the value
*/
int nega_alpha_ordering_nws(Search *search, int alpha, const int depth, const Nws_node_hint node_hint, uint64_t legal, const bool is_end_search, const Search_cancellation_context &cancellation) {
    const uint64_t tt_first_n_nodes = search->n_nodes;
    if (!global_searching || !is_searching(cancellation)) {
        return SEARCH_SCORE_UNDEFINED;
    }
    if (is_end_search) {
        if (depth <= MID_TO_END_DEPTH_MPC || (search->mpc_level == MPC_100_LEVEL && depth <= MID_TO_END_DEPTH)) {
            return search_end_nws(search, alpha,
#if EGAROUCID_ESC_SKIP
                End_nws_entry(node_hint),
#else
                node_hint.is_after_pass(),
#endif
                legal, cancellation);
        }
    } else {
        if (depth <= MID_SIMPLE_ORDERING_DEPTH) {
            return nega_alpha_ordering_nws_simple(search, alpha, depth, node_hint, legal, cancellation.current);
        }
    }
    int v = -SEARCH_SCORE_INF;
    MO_STATS_FRAME(search, depth, is_end_search ? 2 : 0, alpha + 1);
    EGAROUCID_COUNT_SEARCH_NODE(search);
    ALL_SPLIT_COUNT_NWS_VISIT();
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
    all_split_nws_visits.fetch_add(1, std::memory_order_relaxed);
#endif
#if USE_SEARCH_STATISTICS
    ++search->n_nodes_discs[search->n_discs];
#endif
#if USE_END_SC
    if (is_end_search && !node_hint.is_after_pass()
#if EGAROUCID_ESC_SKIP
        && !node_hint.esc_done()
#endif
    ) {
        int stab_res = search_stability_cut_nws(search, alpha);
        if (stab_res != SEARCH_SCORE_UNDEFINED) {
            return MO_STATS_RESULT(stab_res);
        }
    }
#endif
    if (legal == LEGAL_UNDEFINED) {
        legal = search->board.get_legal();
    }
    if (legal == 0ULL) {
        if (node_hint.is_after_pass()) {
            return MO_STATS_RESULT(search_score_from_disc(end_evaluate(&search->board)));
        }
        search->pass();
            v = -nega_alpha_ordering_nws(search, -alpha - 1, depth, Nws_node_hint::after_pass().with_expected(
                nws_child_prediction(node_hint.expected_node(), true)), LEGAL_UNDEFINED, is_end_search, cancellation);
        search->pass();
        return MO_STATS_RESULT(v);
    }
    uint32_t hash_code = search->board.hash();
    transposition_table.prefetch(hash_code);
    uint_fast8_t moves[N_TRANSPOSITION_MOVES] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
    if (transposition_cutoff_nws(search, hash_code, depth, alpha, &v, moves)) {
        return MO_STATS_RESULT(v);
    }
#if USE_MID_MPC
    if (search->mpc_level < MPC_100_LEVEL && depth >= USE_MPC_MIN_DEPTH) {
        if (is_end_search ? mpc_end(search, alpha, alpha + 1, depth, legal, &v, cancellation) : mpc_mid(search, alpha, alpha + 1, depth, legal, &v, node_hint, cancellation)) {
            return MO_STATS_RESULT(v);
        }
    }
#endif
    int best_move = MOVE_UNDEFINED;
    int g;
    const int canput = pop_count_ull(legal);
    // std::vector<Flip_value> move_list(canput);
    Flip_value move_list[MAX_N_BRANCHES];
    int idx = 0;
    int tt_moves_idx0 = -1;
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        calc_flip_value(&move_list[idx], &search->board, cell);
        if (move_list[idx].flip.flip == search->board.opponent) {
            return MO_STATS_RESULT(SEARCH_SCORE_MAX);
        }
        if (cell == moves[0]) {
            tt_moves_idx0 = idx;
        }
        ++idx;
    }
    int n_etc_done = 0;
#if USE_MID_ETC
    if (depth >= MID_ETC_DEPTH_NWS) {
        if (etc_nws(search, move_list, canput, depth, alpha, &v, &n_etc_done
#if EGAROUCID_END_ESC
            , is_end_search
#endif
        )) {
            return MO_STATS_RESULT(v);
        }
    }
#endif
    MO_STATS_PREPARE(move_list, canput, moves);
#if EGAROUCID_YBWC_PREDICT
    Nws_expected_node expected = node_hint.expected_node();
    const bool can_split_early = EGAROUCID_YBWC_ALL_SPLIT && search->use_multi_thread &&
        ybwc_can_split_child(search->mpc_level, depth - 1, is_end_search, thread_pool.size() > 0) &&
        // Endgame MPC probes use midgame search with is_end_search=false.
        // Keep their early splits under the endgame switch as well.
        depth - 1 >= ((is_end_search || search->in_end_mpc_probe)
            ? EGAROUCID_YBWC_ALL_SPLIT_END_MIN_DEPTH : EGAROUCID_YBWC_ALL_SPLIT_MID_MIN_DEPTH) &&
        (!search->in_end_mpc_probe || depth - 1 >= YBWC_END_PROBE_SPLIT_MIN_DEPTH) &&
        thread_pool.get_n_idle() > 0;
#if EGAROUCID_YBWC_CUT_DELAY > 0
    bool cut_delay_predicted = node_hint.expected_node() == Nws_expected_node::cut;
#endif
    if (can_split_early || (search->use_multi_thread &&
        (EGAROUCID_YBWC_ALL_SPLIT_PARENT ||
            ((EGAROUCID_YBWC_CUT_DELAY > 0 || EGAROUCID_YBWC_JOIN_PRIORITY) &&
                ybwc_can_split_child(search->mpc_level, depth - 1, is_end_search, thread_pool.size() > 0) &&
                (!search->in_end_mpc_probe || depth - 1 >= YBWC_END_PROBE_SPLIT_MIN_DEPTH))))) {
        int lower = -SEARCH_SCORE_MAX, upper = SEARCH_SCORE_MAX;
        const int min_depth = EGAROUCID_YBWC_ALL_SPLIT_TT_DEPTH_GAP < 0 ? -1
            : depth - EGAROUCID_YBWC_ALL_SPLIT_TT_DEPTH_GAP;
        if (transposition_table.get_bounds_any_level(search, hash_code, &lower, &upper, min_depth)) {
            if (upper <= alpha + EGAROUCID_YBWC_ALL_SPLIT_MARGIN * SEARCH_SCORE_SCALE)
                expected = Nws_expected_node::all;
            else if (lower > alpha) expected = Nws_expected_node::cut;
        }
#if EGAROUCID_YBWC_CUT_DELAY > 0
        // CUT evidence is unrestricted even if the ALL predictor filters TT depth.
        if (min_depth >= 0)
            transposition_table.get_bounds_any_level(search, hash_code, &lower, &upper, -1);
        cut_delay_predicted = cut_delay_predicted || lower > alpha;
#endif
    }
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
    if (expected != Nws_expected_node::unknown)
        all_split_predictions.fetch_add(1, std::memory_order_relaxed);
#endif
    bool early_done = false;
    const auto predict_children = [&](bool first_remaining) {
#if EGAROUCID_YBWC_ALL_SPLIT_PARENT
        for (int i = 0; i < canput; ++i) {
            if (!move_list[i].flip.flip) continue;
            move_list[i].expected_node = nws_child_prediction(expected, first_remaining);
            first_remaining = false;
        }
#endif
    };
#if EGAROUCID_YBWC_ALL_SPLIT && USE_SHARED_YBWC && USE_YBWC_NWS
    if (expected == Nws_expected_node::all && can_split_early
#if EGAROUCID_YBWC_CUT_DELAY > 0
        && !cut_delay_predicted
#endif
    ) {
        if (is_end_search) {
#if USE_END_NWS_SEARCH_ORDERING
            if (use_end_nws_search_ordering(search, depth))
                move_list_evaluate_end_nws_search(search, move_list, canput, moves, depth, alpha, cancellation);
            else
#endif
            {
                move_list_evaluate_end_nws(search, move_list, canput, moves, cancellation.current);
                MO_STATS_END_SCORED(move_list, canput, 0ULL);
#if EGAROUCID_MO_END_NNUE_MIN_DEPTH > 0
                mo_apply_end_nnue(search, move_list, canput, moves, depth);
#endif
            }
        } else {
            move_list_evaluate_nws(search, move_list, canput, moves, depth, alpha, false, cancellation.current);
            MO_STATS_SCORED(move_list, canput);
        }
        move_list_sort(move_list, canput);
        predict_children(true);
        // The split reserves the first move for this owner before publishing
        // the immutable seed/list. A failed admission falls back to YBWC.
        early_done = ybwc_search_shared(search, &alpha, alpha + 1, &v, &best_move,
            depth, is_end_search, move_list, canput, SEARCH_NODE_NONPV, false, cancellation
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
            , nullptr
#endif
            , true
#if EGAROUCID_YBWC_JOIN_PRIORITY
            , true
#endif
            );
        // Sorting above can move the TT move, including on failed admission.
        tt_moves_idx0 = -1;
        for (int i = 0; i < canput; ++i)
            if (move_list[i].flip.pos == moves[0]) tt_moves_idx0 = i;
    }
#endif
#else
    constexpr bool early_done = false;
#endif
    bool serial_searched = false;
    if (!early_done && tt_moves_idx0 != -1 && move_list[tt_moves_idx0].flip.flip) {
        MO_STATS_BEFORE();
        search->move(&move_list[tt_moves_idx0].flip);
            g = -nega_alpha_ordering_nws(search, -alpha - 1, depth - 1,
#if EGAROUCID_ESC_SKIP
                tt_nws_hint(move_list[tt_moves_idx0], is_end_search).with_expected(
#else
                Nws_node_hint::no_static_eval().with_expected(
#endif
                nws_child_prediction(
#if EGAROUCID_YBWC_PREDICT
                    expected,
#else
                    Nws_expected_node::unknown,
#endif
                    true)), move_list[tt_moves_idx0].n_legal, is_end_search, cancellation);
        search->undo(&move_list[tt_moves_idx0].flip);
        MO_STATS_AFTER(move_list[tt_moves_idx0].flip.pos, g);
        if (v < g) {
            v = g;
            best_move = move_list[tt_moves_idx0].flip.pos;
        }
        serial_searched = true;
        move_list[tt_moves_idx0].flip.flip = 0;
        move_list[tt_moves_idx0].value = -INF;
    }
    int n_serial_extra = 0;
#if EGAROUCID_END_TT2_MODE != 0
    if (!early_done && serial_searched && v <= alpha &&
        (is_end_search || (EGAROUCID_END_TT2_MODE == 2 && search->in_end_mpc_probe)) &&
        moves[1] != MOVE_UNDEFINED && moves[1] != moves[0]) {
        if (!global_searching || !is_searching(cancellation)) {
            return MO_STATS_RESULT(SEARCH_SCORE_UNDEFINED);
        }
        // ETC may already have resolved either TT move. Count only a move
        // actually searched here, and remove it from the remaining siblings.
        for (int i = 0; i < canput; ++i) {
            if (move_list[i].flip.pos == moves[1]) {
                if (move_list[i].flip.flip) {
                    MO_STATS_BEFORE();
                    search->move(&move_list[i].flip);
#if EGAROUCID_YBWC_PREDICT && EGAROUCID_YBWC_ALL_SPLIT_PARENT
                    const auto tt2_hint = tt_nws_hint(move_list[i], is_end_search).with_expected(nws_child_prediction(expected, false));
#else
                    const auto tt2_hint = tt_nws_hint(move_list[i], is_end_search);
#endif
                    g = -nega_alpha_ordering_nws(search, -alpha - 1, depth - 1,
                        tt2_hint, move_list[i].n_legal, is_end_search, cancellation);
                    search->undo(&move_list[i].flip);
                    MO_STATS_AFTER(move_list[i].flip.pos, g);
                    if (!global_searching || !is_searching(cancellation)) {
                        return MO_STATS_RESULT(SEARCH_SCORE_UNDEFINED);
                    }
                    if (v < g) {
                        v = g;
                        best_move = move_list[i].flip.pos;
                    }
                    move_list[i].flip.flip = 0;
                    move_list[i].value = -INF;
                    n_serial_extra = 1;
                }
                break;
            }
        }
    }
#endif
    if (!early_done && v <= alpha) {
        if (is_end_search) {
#if USE_END_NWS_SEARCH_ORDERING
            if (use_end_nws_search_ordering(search, depth)) {
                move_list_evaluate_end_nws_search(search, move_list, canput, moves, depth, alpha, cancellation);
            } else
#endif
            {
                move_list_evaluate_end_nws(search, move_list, canput, moves, cancellation.current);
                MO_STATS_END_SCORED(move_list, canput, 0ULL);
#if EGAROUCID_MO_END_NNUE_MIN_DEPTH > 0
                mo_apply_end_nnue(search, move_list, canput, moves, depth);
#endif
            }
        } else {
            move_list_evaluate_nws(search, move_list, canput, moves, depth, alpha, false, cancellation.current);
            MO_STATS_SCORED(move_list, canput);
        }
#if USE_YBWC_NWS
        if (
            search->use_multi_thread && 
            ybwc_can_split_child(search->mpc_level, depth - 1, is_end_search, thread_pool.size() > 0) &&
            (!search->in_end_mpc_probe || depth - 1 >= YBWC_END_PROBE_SPLIT_MIN_DEPTH) //&&
            //((!is_end_search && depth - 1 <= YBWC_MID_SPLIT_MAX_DEPTH) || (is_end_search && depth - 1 <= YBWC_END_SPLIT_MAX_DEPTH))
        ) {
            move_list_sort(move_list, canput);
#if EGAROUCID_YBWC_PREDICT
            predict_children(!serial_searched);
#endif
            //swap_next_best_move(move_list, 0, canput);
            if (move_list[0].flip.flip) {
                if (!serial_searched) {
                    MO_STATS_BEFORE();
                    search->move(&move_list[0].flip);
                        g = -nega_alpha_ordering_nws(search, -alpha - 1, depth - 1, child_nws_hint(move_list[0], is_end_search), move_list[0].n_legal, is_end_search, cancellation);
                    search->undo(&move_list[0].flip);
                    MO_STATS_AFTER(move_list[0].flip.pos, g);
                    move_list[0].flip.flip = 0;
                    if (v < g) {
                        v = g;
                        best_move = move_list[0].flip.pos;
                    }
                }
#if EGAROUCID_YBWC_CUT_DELAY > 0
                if (v <= alpha && cut_delay_predicted) {
                    for (int i = 0; i < canput && n_serial_extra < EGAROUCID_YBWC_CUT_DELAY; ++i) {
                        if (!move_list[i].flip.flip) continue;
                        if (!global_searching || !is_searching(cancellation))
                            return MO_STATS_RESULT(SEARCH_SCORE_UNDEFINED);
                        MO_STATS_BEFORE();
                        search->move(&move_list[i].flip);
                        g = -nega_alpha_ordering_nws(search, -alpha - 1, depth - 1,
                            child_nws_hint(move_list[i], is_end_search), move_list[i].n_legal, is_end_search, cancellation);
                        search->undo(&move_list[i].flip);
                        MO_STATS_AFTER(move_list[i].flip.pos, g);
                        if (!global_searching || !is_searching(cancellation))
                            return MO_STATS_RESULT(SEARCH_SCORE_UNDEFINED);
                        if (v < g) { v = g; best_move = move_list[i].flip.pos; }
                        move_list[i].flip.flip = 0;
                        move_list[i].value = -INF;
                        ++n_serial_extra;
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
                        ybwc_stats_cut_delay_moves.fetch_add(1, std::memory_order_relaxed);
                        if (v > alpha) ybwc_stats_cut_delay_high.fetch_add(1, std::memory_order_relaxed);
#endif
                        if (v > alpha) break;
                    }
                }
#endif
                if (v <= alpha) {
                    ybwc_search_young_brothers_nws(search, alpha, &v, &best_move, canput - n_etc_done - 1 - n_serial_extra, hash_code, depth, is_end_search, move_list, canput, cancellation
#if EGAROUCID_YBWC_JOIN_PRIORITY
                        , expected == Nws_expected_node::all
#endif
                        );
                }
            }
        } else{
#endif
            for (int move_idx = 0; move_idx < canput - n_etc_done && is_searching(cancellation); ++move_idx) {
                swap_next_best_move(move_list, move_idx, canput);
#if USE_MID_ETC
                if (move_list[move_idx].flip.flip == 0) {
                    break;
                }
#endif
#if EGAROUCID_YBWC_PREDICT && EGAROUCID_YBWC_ALL_SPLIT_PARENT
                move_list[move_idx].expected_node = nws_child_prediction(expected,
                    move_idx == 0 && !serial_searched && n_serial_extra == 0);
#endif
                MO_STATS_BEFORE();
                search->move(&move_list[move_idx].flip);
#if USE_MID_LMR_ALL_PATHS
                {
                    // the same numbering as the YBWC paths: 1 for the first move after the eldest brother
                    const int lmr_reduction = mid_nws_lmr_reduction(search, depth, move_idx + (serial_searched ? 1 : 0) + n_serial_extra, is_end_search);
                    const Nws_node_hint child_hint = child_nws_hint(move_list[move_idx], is_end_search);
                    g = -nega_alpha_ordering_nws(search, -alpha - 1, depth - 1 - lmr_reduction, child_hint, move_list[move_idx].n_legal, is_end_search, cancellation);
                    if (lmr_reduction > 0 && alpha < g && is_searching(cancellation)) {
                        g = -nega_alpha_ordering_nws(search, -alpha - 1, depth - 1, child_hint, move_list[move_idx].n_legal, is_end_search, cancellation);
                    }
                }
#else
                    g = -nega_alpha_ordering_nws(search, -alpha - 1, depth - 1, child_nws_hint(move_list[move_idx], is_end_search), move_list[move_idx].n_legal, is_end_search, cancellation);
#endif
                search->undo(&move_list[move_idx].flip);
                MO_STATS_AFTER(move_list[move_idx].flip.pos, g);
                if (v < g) {
                    v = g;
                    best_move = move_list[move_idx].flip.pos;
                    if (alpha < v) {
#if USE_KILLER_MOVE_MO && USE_KILLER_MOVE_NWS_MO
                        if (!is_end_search) {
                            search->update_heuristics_on_cutoff(move_list[move_idx].flip.pos, depth);
                        }
#endif
                        break;
                    }
                }
            }
#if USE_YBWC_NWS
        }
#endif
    }
    if (
#if !USE_DIM0_ONLY_EVALUATION
        !search->use_dim0_mpc_eval &&
#endif
        global_searching && is_searching(cancellation)
    ) {
        transposition_table.reg(search, hash_code, depth, alpha, alpha + 1, v, best_move, search->n_nodes - tt_first_n_nodes);
    }
    return MO_STATS_RESULT(v);
}

inline int nega_alpha_ordering_nws(Search *search, int alpha, const int depth, const Nws_node_hint node_hint, uint64_t legal, const bool is_end_search, bool *searching) {
    if (!is_end_search && depth <= MID_SIMPLE_ORDERING_DEPTH) {
        return nega_alpha_ordering_nws_simple(search, alpha, depth, node_hint, legal, searching);
    }
    const Search_cancellation_context cancellation{searching, nullptr};
    return nega_alpha_ordering_nws(search, alpha, depth, node_hint, legal, is_end_search, cancellation);
}
