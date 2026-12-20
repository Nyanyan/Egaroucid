/*
    Egaroucid Project

    @file midsearch.hpp
        Search midgame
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
#include "move_ordering.hpp"
#include "pv_ordering.hpp"
#include "pv_stats.hpp"
#include "mo_stats.hpp"
#include "multi_probcut.hpp"
#include "thread_pool.hpp"
#include "ybwc_split_policy.hpp"
#include "util.hpp"
#include "stability_cutoff.hpp"
#include "endsearch.hpp"
#include "midsearch_nws.hpp"
#include "pv_mo_acc95.hpp"
#ifndef NO_BOOK
#include "book.hpp"
#endif

inline int aspiration_search(Search *search, int alpha, int beta, int predicted_value, const int depth, const bool skipped, uint64_t legal, const bool is_end_search, Search_node_type node_type, const Search_cancellation_context &cancellation);

constexpr int LAZY_SMP_ROOT_FOCUS_BONUS = W_1ST_MOVE * 2;
constexpr int LAZY_SMP_ROOT_TOP_PENALTY = W_2ND_MOVE;
constexpr int LAZY_SMP_ROOT_SECONDARY_BONUS = W_2ND_MOVE / 2;

inline void apply_lazy_smp_root_order_bias(Search *search, Flip_value move_list[], int canput, int depth, bool is_end_search) {
    if (is_end_search || search->lazy_smp_worker_idx <= 0 || search->get_ply() != 0 || canput <= 1) {
        return;
    }
    move_list_sort(move_list, canput);
    const int span = std::min(canput, is_end_search ? 4 : 6);
    if (span <= 1) {
        return;
    }
    const int focus = 1 + ((search->lazy_smp_worker_idx * 3 + depth + search->mpc_level) % (span - 1));
    for (int rank = 0; rank < canput; ++rank) {
        if (rank == focus) {
            move_list[rank].value += LAZY_SMP_ROOT_FOCUS_BONUS;
        } else if (rank == 0) {
            move_list[rank].value -= LAZY_SMP_ROOT_TOP_PENALTY;
        } else if (rank < span) {
            const int distance = rank > focus ? rank - focus : focus - rank;
            move_list[rank].value += LAZY_SMP_ROOT_SECONDARY_BONUS / (distance + 1);
        }
    }
}

/*
    @brief Get a value with last move with Nega-Alpha algorithm

    No move ordering. Just search it.

    @param search               search information
    @param alpha                alpha value
    @param beta                 beta value
    @param skipped              already passed?
    @param searching            flag for terminating this search
    @return the value
*/
inline int nega_alpha_eval1(Search *search, int alpha, int beta, const bool skipped) {
    EGAROUCID_COUNT_SEARCH_NODE(search);
#if USE_SEARCH_STATISTICS
    ++search->n_nodes_discs[search->n_discs];
#endif
    int v = -SEARCH_SCORE_INF;
    uint64_t legal = search->board.get_legal();
    if (legal == 0ULL) {
        if (skipped) {
            return search_score_from_disc(end_evaluate(&search->board));
        }
        search->pass();
            v = -nega_alpha_eval1(search, -beta, -alpha, true);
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
                g = -mid_evaluate_for_search_near<true>(search, -alpha);
            search->undo(&flip);
            if (v < g) {
                if (alpha < g) {
                    if (beta <= g) {
                        return g;
                    }
                    alpha = g;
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
    //             if (beta <= g) {
    //                 return g;
    //             }
    //             alpha = g;
    //         }
    //         v = g;
    //     }
    // }
    return v;
}


// inline int nega_alpha_simple(Search *search, int alpha, int beta, const int depth, const bool skipped) {
//     ++search->n_nodes;
// #if USE_SEARCH_STATISTICS
//     ++search->n_nodes_discs[search->n_discs];
// #endif
//     int v = -SEARCH_SCORE_INF;
//     uint64_t legal = search->board.get_legal();
//     if (legal == 0ULL) {
//         if (skipped) {
//             return search_score_from_disc(end_evaluate(&search->board));
//         }
//         search->pass();
//             v = -nega_alpha_simple(search, -beta, -alpha, depth, true);
//         search->pass();
//         return v;
//     }
//     int g;
//     Flip flip;
//     for (int i = 0; i < N_STATIC_CELL_PRIORITY; ++i) {
//         uint64_t l = legal & static_cell_priority[i];
//         for (uint_fast8_t cell = first_bit(&l); l; cell = next_bit(&l)) {
//             calc_flip(&flip, &search->board, cell);
//             search->move(&flip);
//                 g = -nega_alpha_end_simple(search, -beta, -alpha, depth - 1, false);
//             search->undo(&flip);
//             ++search->n_nodes;
//             if (v < g) {
//                 if (alpha < g) {
//                     if (beta <= g) {
//                         return g;
//                     }
//                     alpha = g;
//                 }
//                 v = g;
//             }
//         }
//     }
//     return v;
// }


/*
    @brief Get a value with given depth with Negascout algorithm

    Search with move ordering for midgame

    @param search               search information
    @param alpha                alpha value
    @param beta                 beta value
    @param depth                remaining depth
    @param skipped              already passed?
    @param legal                for use of previously calculated legal bitboard
    @param is_end_search        search till the end?
    @param cancellation         linked flags for terminating this search
    @return the value
*/
int nega_scout_node(Search *search, int alpha, int beta, const int depth, const bool skipped, uint64_t legal, const bool is_end_search, Search_node_type node_type, const Search_cancellation_context &cancellation) {
    const uint64_t tt_first_n_nodes = search->n_nodes;
    if (!global_searching || !is_searching(cancellation)) {
        return SEARCH_SCORE_UNDEFINED;
    }
    if (alpha + 1 == beta) {
        return nega_alpha_ordering_nws(
            search, alpha, depth,
            skipped ? Nws_node_hint::after_pass() : Nws_node_hint::no_static_eval(),
            legal, is_end_search, cancellation
        );
    }
    if (is_end_search && search->n_discs == HW2 - 4
#ifdef EGAROUCID_PV_MO_SCORED
        && !(is_pv_node(node_type) && pv_scored_config(depth,true) && !pv_scored_config(depth,true)->current_order)
#endif
    ) {
        PV_STATS_FRAME(search, depth, true, alpha, beta, false, is_pv_node(node_type));
#ifdef EGAROUCID_PV_FEATURES
        Pv_last4_trace trace;
        const int value = search_score_from_disc(-last4(search, score_floor_div(-beta), score_ceil_div(-alpha), &trace));
        pv_frame.kernel(trace);
        return PV_STATS_RESULT(value);
#else
        return PV_STATS_RESULT(search_score_from_disc(-last4(search, score_floor_div(-beta), score_ceil_div(-alpha))));
#endif
    }
    if (search->n_discs == HW2) {
        return search_score_from_disc(end_evaluate(&search->board));
    }
    if (!is_end_search) {
        const int n_empties = HW2 - search->n_discs;
        if (should_extend_pv_to_end(
            depth,
            n_empties,
            search->pv_extension_empties,
            is_end_search,
            node_type
        )) {
            ++search->n_pv_extensions;
            count_pv_extension(search->thread_id);
            return nega_scout_node(
                search,
                alpha,
                beta,
                n_empties,
                skipped,
                legal,
                true,
                node_type,
                cancellation
            );
        }
        if (depth == 1) {
            return nega_alpha_eval1(search, alpha, beta, skipped);
        }
        if (depth == 0) {
            EGAROUCID_COUNT_SEARCH_NODE(search);
            return mid_evaluate_for_search_near<true>(search, alpha, Nnue_lazy_site::depth0);
        }
    }
    PV_STATS_FRAME(search, depth, is_end_search, alpha, beta, false, is_pv_node(node_type));
    MO_STATS_FRAME(search, depth, !is_end_search && is_pv_node(node_type) ? 1 : -1, beta);
    EGAROUCID_COUNT_SEARCH_NODE(search);
    int first_alpha = alpha;
    int first_beta = beta;
#if USE_SEARCH_STATISTICS
    ++search->n_nodes_discs[search->n_discs];
#endif
#if USE_END_SC
    if (is_end_search) {
        int stab_res = search_stability_cut(search, &alpha, &beta);
        if (stab_res != SEARCH_SCORE_UNDEFINED) {
            return PV_STATS_RESULT(MO_STATS_RESULT(stab_res));
        }
    }
#endif
    if (legal == LEGAL_UNDEFINED) {
        legal = search->board.get_legal();
    }
    int v = -SEARCH_SCORE_INF;
    if (legal == 0ULL) {
        if (skipped) {
            return PV_STATS_RESULT(MO_STATS_RESULT(search_score_from_disc(end_evaluate(&search->board))));
        }
        search->pass();
            v = -nega_scout_node(search, -beta, -alpha, depth, true, LEGAL_UNDEFINED, is_end_search, node_type, cancellation);
        search->pass();
        return PV_STATS_RESULT(MO_STATS_RESULT(v));
    }
    uint32_t hash_code = search->board.hash();
    transposition_table.prefetch(hash_code);
    uint_fast8_t moves[N_TRANSPOSITION_MOVES] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
    Tt_move_kind tt_kind = Tt_move_kind::UNVERIFIED;
    if (is_pv_node(node_type)) {
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED) || EGAROUCID_PV_MO_TT_KIND
        transposition_table.get_moves_any_level_with_kind(&search->board, hash_code, moves, &tt_kind);
#else
        transposition_table.get_moves_any_level(&search->board, hash_code, moves);
#endif
    } else if (transposition_cutoff(search, hash_code, depth, &alpha, &beta, &v, moves)) {
        return PV_STATS_RESULT(MO_STATS_RESULT(v));
    }
    int best_move = MOVE_UNDEFINED;
    const int canput = pop_count_ull(legal);
    // std::vector<Flip_value> move_list(canput);
    Flip_value move_list[MAX_N_BRANCHES];
    int idx = 0;
    int tt_moves_idx0 = -1;
    // The loop uses a copy of legal: next_bit() clears the bits, so legal was 0 after this loop,
    // and mpc() below was called with legal == 0. nega_alpha_ordering_nws() takes legal == 0 as "no legal move":
    // the shallow search of Multi-ProbCut (depth >= 2) passed and searched the board with the opponent to move,
    // instead of this board. (nega_alpha_ordering_nws() calls mpc() before its loop, with the right legal.)
    uint64_t legal_copy = legal;
    for (uint_fast8_t cell = first_bit(&legal_copy); legal_copy; cell = next_bit(&legal_copy)) {
        calc_flip_value(&move_list[idx], &search->board, cell);
        if (move_list[idx].flip.flip == search->board.opponent) {
            return PV_STATS_RESULT(MO_STATS_RESULT(SEARCH_SCORE_MAX));
        }
        if (cell == moves[0]) {
            tt_moves_idx0 = idx;
        }
        ++idx;
    }
    int n_etc_done = 0;
#if USE_MID_ETC
    if (!is_pv_node(node_type) && depth >= MID_ETC_DEPTH) {
        if (etc(search, move_list, canput, depth, &alpha, &beta, &v, &n_etc_done)) {
            return PV_STATS_RESULT(MO_STATS_RESULT(v));
        }
    }
#endif
#if USE_MID_MPC
    if (!is_pv_node(node_type) && search->mpc_level < MPC_100_LEVEL && depth >= USE_MPC_MIN_DEPTH) {
        if (is_end_search ? mpc_end(search, alpha, beta, depth, legal, &v, cancellation) : mpc_mid(search, alpha, beta, depth, legal, &v, cancellation)) {
            return PV_STATS_RESULT(MO_STATS_RESULT(v));
        }
    }
#endif
    int g;
#if USE_ASPIRATION_NEGASCOUT
    if (beta - alpha >= 4 * SEARCH_SCORE_SCALE && depth >= 5) {
        int l = -SEARCH_SCORE_MAX, u = SEARCH_SCORE_MAX;
        transposition_table.get_bounds(search, hash_code, depth - 5, &l, &u);
        if (l == u && alpha < l && l < beta && !((l % (2 * SEARCH_SCORE_SCALE)) && is_end_search)) {
            return PV_STATS_RESULT(MO_STATS_RESULT(aspiration_search(search, alpha, beta, l, depth, skipped, legal, is_end_search, node_type, cancellation)));
        }
    }
#endif
    MO_STATS_PREPARE(move_list, canput, moves);
    PV_STATS_PREPARE(move_list, canput, moves, tt_kind);
#if EGAROUCID_PV_MO_ACC95
#if EGAROUCID_PV_MO_ACC95_METRICS
    Pv_acc95_observation acc95_observation(search,depth,is_end_search,is_pv_node(node_type),canput);
#endif
    const bool par_ordered = is_pv_node(node_type) && pv_mo_acc95_order(search, move_list, canput, moves, depth, is_end_search, cancellation);
#endif
    bool serial_searched = false;
    if (tt_moves_idx0 != -1 && move_list[tt_moves_idx0].flip.flip && !pv_ordering_demote_tt(depth, tt_kind, is_pv_node(node_type))
#if EGAROUCID_PV_MO_ACC95
        && !par_ordered
#endif
#ifdef EGAROUCID_PV_MO_SCORED
        && pv_scored_tt_first(search, depth, is_end_search, is_pv_node(node_type), moves[0])
#endif
    ) {
        MO_STATS_BEFORE();
        PV_STATS_BEFORE();
        search->move(&move_list[tt_moves_idx0].flip);
            g = -nega_scout_node(search, -beta, -alpha, depth - 1, false, move_list[tt_moves_idx0].n_legal, is_end_search, search_child_node_type(node_type), cancellation);
        search->undo(&move_list[tt_moves_idx0].flip);
        MO_STATS_AFTER(move_list[tt_moves_idx0].flip.pos, g);
        PV_STATS_AFTER(0, g, alpha);
        PV_STATS_CHILD(move_list[tt_moves_idx0].flip.pos, g);
#if EGAROUCID_PV_MO_ACC95 && EGAROUCID_PV_MO_ACC95_METRICS
    acc95_observation.child(0,g,first_alpha,first_beta);
#endif
        if (v < g) {
            v = g;
            best_move = move_list[tt_moves_idx0].flip.pos;
            if (alpha < v) {
                alpha = v;
            }
        }
        serial_searched = true;
        move_list[tt_moves_idx0].flip.flip = 0;
        move_list[tt_moves_idx0].value = -INF;
    }
    if (alpha < beta) {
        PV_STATS_ORDERING_WINDOW(alpha, beta);
#if EGAROUCID_PV_MO_ACC95
        if (!par_ordered)
#endif
        move_list_evaluate_pv(search, move_list, canput, moves, tt_kind, depth, alpha, beta, is_end_search, cancellation.current, is_pv_node(node_type));
#if EGAROUCID_PV_MO_ACC95 && EGAROUCID_PV_MO_ACC95_METRICS
        acc95_observation.order(move_list,canput,serial_searched?moves[0]:MOVE_UNDEFINED);
#endif
        PV_STATS_SCORE(move_list, canput);
        MO_STATS_SCORED(move_list, canput);
#if USE_YBWC_NEGASCOUT
        if (search->use_multi_thread && ybwc_can_split_child(search->mpc_level, depth - 1, is_end_search, thread_pool.size() > 0)) {
            move_list_sort(move_list, canput);
            if (move_list[0].flip.flip) {
                if (!serial_searched) {
                    MO_STATS_BEFORE();
                    PV_STATS_BEFORE();
                    search->move(&move_list[0].flip);
                        g = -nega_scout_node(search, -beta, -alpha, depth - 1, false, move_list[0].n_legal, is_end_search, search_child_node_type(node_type), cancellation);
                    search->undo(&move_list[0].flip);
                    MO_STATS_AFTER(move_list[0].flip.pos, g);
                    PV_STATS_AFTER(0, g, alpha);
                    PV_STATS_CHILD(move_list[0].flip.pos, g);
#if EGAROUCID_PV_MO_ACC95 && EGAROUCID_PV_MO_ACC95_METRICS
    acc95_observation.child(0,g,first_alpha,first_beta);
#endif
                    move_list[0].flip.flip = 0;
                    if (v < g) {
                        v = g;
                        best_move = move_list[0].flip.pos;
                        if (alpha < v) {
                            alpha = v;
                        }
                    }
                }
                if (alpha < beta) {
                    ybwc_search_young_brothers(search, &alpha, &beta, &v, &best_move, canput - n_etc_done - 1, hash_code, depth, is_end_search, move_list, canput, node_type, false, cancellation PV_STATS_PARENT_ARG);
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
                MO_STATS_BEFORE();
                PV_STATS_BEFORE();
                search->move(&move_list[move_idx].flip);
                    if (v == -SEARCH_SCORE_INF) {
                        g = -nega_scout_node(search, -beta, -alpha, depth - 1, false, move_list[move_idx].n_legal, is_end_search, search_child_node_type(node_type), cancellation);
                        PV_STATS_AFTER(0, g, alpha);
                    } else{
                        g = -nega_alpha_ordering_nws(search, -alpha - 1, depth - 1, child_nws_hint(move_list[move_idx], is_end_search).with_expected(Nws_expected_node::cut), move_list[move_idx].n_legal, is_end_search, cancellation);
                        PV_STATS_AFTER(1, g, alpha);
                        if (alpha < g && g < beta) {
                            PV_STATS_BEFORE();
                            g = -nega_scout_node(search, -beta, -g, depth - 1, false, move_list[move_idx].n_legal, is_end_search, search_child_node_type(node_type), cancellation);
                            PV_STATS_AFTER(3, g, alpha);
                        }
                    }
                search->undo(&move_list[move_idx].flip);
                PV_STATS_CHILD(move_list[move_idx].flip.pos, g);
#if EGAROUCID_PV_MO_ACC95 && EGAROUCID_PV_MO_ACC95_METRICS
    acc95_observation.child(0,g,first_alpha,first_beta);
#endif
                MO_STATS_AFTER(move_list[move_idx].flip.pos, g);
                if (v < g) {
                    v = g;
                    best_move = move_list[move_idx].flip.pos;
                    if (alpha < v) {
                        if (beta <= v) {
#if USE_KILLER_MOVE_MO
                            if (!is_end_search) {
                            // Update all heuristics on beta cutoff
                                search->update_heuristics_on_cutoff(move_list[move_idx].flip.pos, depth);
                            }
#endif
                            break;
                        }
                        alpha = v;
                    }
                }
            }
#if USE_YBWC_NEGASCOUT
        }
#endif
    }
    if (
#if !USE_DIM0_ONLY_EVALUATION
        !search->use_dim0_mpc_eval &&
#endif
        is_searching(cancellation) && global_searching
    ) {
        transposition_table.reg(search, hash_code, depth, first_alpha, first_beta, v, best_move, search->n_nodes - tt_first_n_nodes);
    }
#if EGAROUCID_PV_MO_ACC95 && EGAROUCID_PV_MO_ACC95_METRICS
    acc95_observation.finish(best_move,v,first_alpha,first_beta,pv_par_searching(cancellation));
#endif
    return PV_STATS_FINAL(MO_STATS_RESULT(v), best_move);
}

int nega_scout_node(Search *search, int alpha, int beta, const int depth, const bool skipped, uint64_t legal, const bool is_end_search, Search_node_type node_type, bool *searching) {
    const Search_cancellation_context cancellation{searching, nullptr};
    return nega_scout_node(search, alpha, beta, depth, skipped, legal, is_end_search, node_type, cancellation);
}

inline int nega_scout(Search *search, int alpha, int beta, const int depth, const bool skipped, uint64_t legal, const bool is_end_search, bool *searching) {
    search->configure_move_ordering(depth, is_end_search);
    search->configure_pv_extension(depth, is_end_search);
    return nega_scout_node(search, alpha, beta, depth, skipped, legal, is_end_search, SEARCH_NODE_PV, searching);
}




// int nega_scout_policy(Search *search, int alpha, int beta, const int depth, bool skipped, uint64_t legal, const bool is_end_search, bool *searching) {
//     if (!global_searching || !(*searching)) {
//         return SEARCH_SCORE_UNDEFINED;
//     }
//     ++search->n_nodes;
//     int first_alpha = alpha;
//     int first_beta = beta;
// #if USE_SEARCH_STATISTICS
//     ++search->n_nodes_discs[search->n_discs];
// #endif
//     if (legal == LEGAL_UNDEFINED) {
//         legal = search->board.get_legal();
//     }
//     int v = -SEARCH_SCORE_INF;
//     if (legal == 0ULL) {
//         if (skipped) {
//             return MOVE_NOMOVE;
//         }
//         search->pass();
//             int policy = nega_scout_policy(search, -beta, -alpha, depth, true, LEGAL_UNDEFINED, is_end_search, searching);
//         search->pass();
//         return policy;
//     }
//     uint32_t hash_code = search->board.hash();
//     transposition_table.prefetch(hash_code);
//     uint_fast8_t moves[N_TRANSPOSITION_MOVES] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
//     transposition_table.get_moves_any_level(&search->board, hash_code, moves);
//     int best_move = MOVE_UNDEFINED;
//     const int canput = pop_count_ull(legal);
//     // std::vector<Flip_value> move_list(canput);
//     Flip_value move_list[MAX_N_BRANCHES];
//     int idx = 0;
//     int tt_moves_idx0 = -1;
//     for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
//         calc_flip(&move_list[idx].flip, &search->board, cell);
//         if (move_list[idx].flip.flip == search->board.opponent) {
//             return cell;
//         }
//         if (cell == moves[0]) {
//             tt_moves_idx0 = idx;
//         }
//         ++idx;
//     }
//     int n_etc_done = 0;
//     int g;
//     bool serial_searched = false;
//     if (tt_moves_idx0 != -1 && move_list[tt_moves_idx0].flip.flip) {
//         search->move(&move_list[tt_moves_idx0].flip);
//             g = -nega_scout(search, -beta, -alpha, depth - 1, false, move_list[tt_moves_idx0].n_legal, is_end_search, searching);
//         search->undo(&move_list[tt_moves_idx0].flip);
//         if (v < g) {
//             v = g;
//             best_move = move_list[tt_moves_idx0].flip.pos;
//             if (alpha < v) {
//                 alpha = v;
//             }
//         }
//         serial_searched = true;
//         move_list[tt_moves_idx0].flip.flip = 0;
//         move_list[tt_moves_idx0].value = -INF;
//     }
//     if (alpha < beta) {
//         move_list_evaluate(search, move_list, canput, moves, depth, alpha, beta, searching);
// #if USE_YBWC_NEGASCOUT
//         if (search->use_multi_thread && ((!is_end_search && depth - 1 >= YBWC_MID_SPLIT_MIN_DEPTH) || (is_end_search && depth - 1 >= YBWC_END_SPLIT_MIN_DEPTH))) {
//             move_list_sort(move_list, canput);
//             if (move_list[0].flip.flip) {
//                 if (!serial_searched) {
//                     search->move(&move_list[0].flip);
//                         g = -nega_scout(search, -beta, -alpha, depth - 1, false, move_list[0].n_legal, is_end_search, searching);
//                     search->undo(&move_list[0].flip);
//                     move_list[0].flip.flip = 0;
//                     if (v < g) {
//                         v = g;
//                         best_move = move_list[0].flip.pos;
//                         if (alpha < v) {
//                             alpha = v;
//                         }
//                     }
//                 }
//                 if (alpha < beta) {
//                     ybwc_search_young_brothers(search, &alpha, &beta, &v, &best_move, canput - n_etc_done - 1, hash_code, depth, is_end_search, move_list, canput, false, searching);
//                 }
//             }
//         } else{
// #endif
//             for (int move_idx = 0; move_idx < canput - n_etc_done && *searching; ++move_idx) {
//                 swap_next_best_move(move_list, move_idx, canput);
// #if USE_MID_ETC
//                 if (move_list[move_idx].flip.flip == 0) {
//                     break;
//                 }
// #endif
//                 search->move(&move_list[move_idx].flip);
//                     if (v == -SEARCH_SCORE_INF) {
//                         g = -nega_scout(search, -beta, -alpha, depth - 1, false, move_list[move_idx].n_legal, is_end_search, searching);
//                     } else{
//                         g = -nega_alpha_ordering_nws(search, -alpha - 1, depth - 1, false, move_list[move_idx].n_legal, is_end_search, searching);
//                         if (alpha < g && g < beta) {
//                             g = -nega_scout(search, -beta, -g, depth - 1, false, move_list[move_idx].n_legal, is_end_search, searching);
//                         }
//                     }
//                 search->undo(&move_list[move_idx].flip);
//                 if (v < g) {
//                     v = g;
//                     best_move = move_list[move_idx].flip.pos;
//                     if (alpha < v) {
//                         if (beta <= v) {
// #if USE_KILLER_MOVE_MO
//                             search->update_heuristics_on_cutoff(move_list[move_idx].flip.pos, depth);
// #endif
//                             break;
//                         }
//                         alpha = v;
//                     }
//                 }
//             }
// #if USE_YBWC_NEGASCOUT
//         }
// #endif
//     }
//     if (*searching && global_searching) {
//         transposition_table.reg(search, hash_code, depth, first_alpha, first_beta, v, best_move);
//     }
//     return best_move;
// }





#if USE_ASPIRATION_NEGASCOUT
/*
    @brief aspiration search used in endgame search

    Used in PV node, if predicted value is available
    Based on MTD-f algorithm

    @param search               search information
    @param alpha                alpha value
    @param beta                 beta value
    @param predicted_value      value prediction
    @param depth                remaining depth
    @param is_end_search        search till the end?
    @param is_main_search       is this main search? (used for logging)
    @param best_move            previously calculated best move
    @param clogs                previously found clog moves
    @param legal                legal moves in bitboard
    @return pair of value and best move
*/
inline int aspiration_search(Search *search, int alpha, int beta, int predicted_value, const int depth, const bool skipped, uint64_t legal, const bool is_end_search, Search_node_type node_type, const Search_cancellation_context &cancellation) {
    int pred_alpha = predicted_value - SEARCH_SCORE_SCALE;
    int pred_beta = predicted_value + SEARCH_SCORE_SCALE;
    int g = nega_scout_node(search, pred_alpha, pred_beta, depth, false, LEGAL_UNDEFINED, is_end_search, node_type, cancellation);
    if (pred_alpha < g && g < pred_beta) {
        return g;
    } else if (g <= pred_alpha) {
        if (g <= alpha) {
            return g;
        }
        beta = g;
    } else if (pred_beta <= g) {
        if (beta <= g) {
            return g;
        }
        alpha = g;
    }
    return nega_scout_node(search, alpha, beta, depth, false, LEGAL_UNDEFINED, is_end_search, node_type, cancellation);
}
#endif

/*
    @brief Wrapper of nega_scout

    This function is used in root node

    @param search               search information
    @param alpha                alpha value
    @param beta                 beta value
    @param depth                remaining depth
    @param is_end_search        search till the end?
    @param is_main_search       is this main search? (used for logging)
    @param best_move            previously calculated best move
    @param clogs                previously found clog moves
    @param legal                legal moves in bitboard
    @return pair of value and best move
*/
std::pair<int, int> first_nega_scout_legal(Search *search, int alpha, int beta, const int depth, const bool is_end_search, const std::vector<Clog_result> clogs, uint64_t legal, uint64_t strt, bool *searching) {
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
    try {
#endif
    const uint64_t tt_first_n_nodes = search->n_nodes;
    alpha = search_alpha_from_disc(alpha);
    beta = search_beta_from_disc(beta);
#ifdef EGAROUCID_NNUE_CALL_SAMPLE
    nnue_call_sample_root_empties.store(HW2 - search->n_discs, std::memory_order_relaxed);
#endif
    search->configure_move_ordering(depth, is_end_search);
    search->configure_pv_extension(depth, is_end_search);
    PV_STATS_FRAME(search, depth, is_end_search, alpha, beta, true, true);
    EGAROUCID_COUNT_SEARCH_NODE(search);
#if USE_SEARCH_STATISTICS
    ++search->n_nodes_discs[search->n_discs];
#endif
    int g, v = -SEARCH_SCORE_INF, first_alpha = alpha;
    if (legal == 0ULL) {
        return std::make_pair(SCORE_UNDEFINED, -1);
    }
    bool is_all_legal = legal == search->board.get_legal();
    int best_move = MOVE_UNDEFINED;
    for (const Clog_result clog: clogs) {
        if (legal & (1ULL << clog.pos)) {
            if (v < search_score_from_disc(clog.val)) {
                v = search_score_from_disc(clog.val);
                best_move = clog.pos;
                if (alpha < v) {
                    alpha = v;
                }
            }
            legal &= ~(1ULL << clog.pos);
        }
    }
    uint32_t hash_code = search->board.hash();
#if EGAROUCID_PV_MO_ACC95 && EGAROUCID_PV_MO_ACC95_METRICS
    Pv_acc95_observation acc95_root_observation(search,depth,is_end_search,true,pop_count_ull(legal));
#endif
    if (alpha < beta && legal) {
        const int canput = pop_count_ull(legal);
        // std::vector<Flip_value> move_list(canput);
        Flip_value move_list[MAX_N_BRANCHES];
        int idx = 0;
        for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
            calc_flip_value(&move_list[idx], &search->board, cell);
            if (move_list[idx].flip.flip == search->board.opponent) {
                (void)PV_STATS_RESULT(SEARCH_SCORE_MAX);
                return std::make_pair(SCORE_MAX, (int)cell);
            }
            ++idx;
        }
        uint_fast8_t moves[N_TRANSPOSITION_MOVES] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
        Tt_move_kind tt_kind = Tt_move_kind::UNVERIFIED;
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED) || EGAROUCID_PV_MO_TT_KIND
        transposition_table.get_moves_any_level_with_kind(&search->board, hash_code, moves, &tt_kind);
#else
        transposition_table.get_moves_any_level(&search->board, hash_code, moves);
#endif
        PV_STATS_ORDERING_WINDOW(alpha, beta);
        PV_STATS_PREPARE(move_list, canput, moves, tt_kind);
#if EGAROUCID_PV_MO_ACC95
        const Search_cancellation_context par_cancel{searching, nullptr};
        if (!pv_mo_acc95_order(search, move_list, canput, moves, depth, is_end_search, par_cancel))
#endif
        move_list_evaluate_pv(search, move_list, canput, moves, tt_kind, depth, alpha, beta, is_end_search, searching);
#if EGAROUCID_PV_MO_ACC95 && EGAROUCID_PV_MO_ACC95_METRICS
        acc95_root_observation.order(move_list,canput);
#endif
        PV_STATS_SCORE(move_list, canput);
        apply_lazy_smp_root_order_bias(search, move_list, canput, depth, is_end_search);
#if USE_YBWC_NEGASCOUT
        if (
            search->use_multi_thread && 
            ybwc_can_split_child(search->mpc_level, depth - 1, is_end_search, thread_pool.size() > 0) //&&
            //((!is_end_search && depth - 1 <= YBWC_MID_SPLIT_MAX_DEPTH) || (is_end_search && depth - 1 <= YBWC_END_SPLIT_MAX_DEPTH))
        ) {
            move_list_sort(move_list, canput);
            if (move_list[0].flip.flip) {
                PV_STATS_BEFORE();
                search->move(&move_list[0].flip);
                    g = -nega_scout_node(search, -beta, -alpha, depth - 1, false, move_list[0].n_legal, is_end_search, SEARCH_NODE_PV, searching);
                search->undo(&move_list[0].flip);
                PV_STATS_AFTER(0, g, alpha);
                PV_STATS_CHILD(move_list[0].flip.pos, g);
                move_list[0].flip.flip = 0;
                if (v < g) {
                    v = g;
                    best_move = move_list[0].flip.pos;
                    if (alpha < v) {
                        alpha = v;
                    }
                }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                if (alpha < beta && search_cancellation_load(searching)) {
#else
                if (alpha < beta && *searching) {
#endif
                    ybwc_search_young_brothers(search, &alpha, &beta, &v, &best_move, canput - 1, hash_code, depth, is_end_search, move_list, canput, SEARCH_NODE_PV, true, searching PV_STATS_PARENT_ARG);
                }
            }
        } else{
#endif
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            for (int move_idx = 0; move_idx < canput && search_cancellation_load(searching); ++move_idx) {
#else
            for (int move_idx = 0; move_idx < canput && *searching; ++move_idx) {
#endif
                swap_next_best_move(move_list, move_idx, canput);
                PV_STATS_BEFORE();
                search->move(&move_list[move_idx].flip);
                    if (v == -SEARCH_SCORE_INF) {
                        g = -nega_scout_node(search, -beta, -alpha, depth - 1, false, move_list[move_idx].n_legal, is_end_search, SEARCH_NODE_PV, searching);
                        PV_STATS_AFTER(0, g, alpha);
                    } else{
                        g = -nega_alpha_ordering_nws(search, -alpha - 1, depth - 1, child_nws_hint(move_list[move_idx], is_end_search).with_expected(Nws_expected_node::cut), move_list[move_idx].n_legal, is_end_search, searching);
                        PV_STATS_AFTER(1, g, alpha);
                        if (alpha < g && g < beta) {
                            PV_STATS_BEFORE();
                            g = -nega_scout_node(search, -beta, -g, depth - 1, false, move_list[move_idx].n_legal, is_end_search, SEARCH_NODE_PV, searching);
                            PV_STATS_AFTER(3, g, alpha);
                        }
                    }
                search->undo(&move_list[move_idx].flip);
                PV_STATS_CHILD(move_list[move_idx].flip.pos, g);
                //std::cerr << move_idx << " " << idx_to_coord(move_list[move_idx].flip.pos) << " " << g << " " << alpha << "," << beta << std::endl;
                if (v < g) {
                    v = g;
                    best_move = move_list[move_idx].flip.pos;
                    if (alpha < v) {
                        if (beta <= v) {
#if USE_KILLER_MOVE_MO
                            if (!is_end_search) {
                                search->update_heuristics_on_cutoff(move_list[move_idx].flip.pos, depth);
                            }
#endif
                            break;
                        }
                        alpha = v;
                    }
                }
            }
#if USE_YBWC_NEGASCOUT
        }
#endif
    }
    if (
#if !USE_DIM0_ONLY_EVALUATION
        !search->use_dim0_mpc_eval &&
#endif
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        search_cancellation_load(searching) && global_searching && is_all_legal
#else
        *searching && global_searching && is_all_legal
#endif
    ) {
        transposition_table.reg(search, hash_code, depth, first_alpha, beta, v, best_move, search->n_nodes - tt_first_n_nodes);
    }
#if EGAROUCID_PV_MO_ACC95 && EGAROUCID_PV_MO_ACC95_METRICS
    acc95_root_observation.finish(best_move,v,first_alpha,beta,search_cancellation_load(searching)&&global_searching);
#endif
    (void)PV_STATS_FINAL(v, best_move);
    return std::make_pair(search_score_to_disc(v), best_move);
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
    } catch (const Search_node_budget_exhausted &) {
        search->screen_node_interrupted = true;
        return {SCORE_UNDEFINED, MOVE_UNDEFINED};
    }
#endif
}

/*
    @brief Wrapper of nega_scout

    This function is used in root node

    @param search               search information
    @param alpha                alpha value
    @param beta                 beta value
    @param depth                remaining depth
    @param is_end_search        search till the end?
    @param is_main_search       is this main search? (used for logging)
    @param best_move            previously calculated best move
    @param clogs                previously found clog moves
    @return pair of value and best move
*/
std::pair<int, int> first_nega_scout(Search *search, int alpha, int beta, const int depth, const bool is_end_search, const std::vector<Clog_result> clogs, uint64_t strt, bool *searching) {
    return first_nega_scout_legal(search, alpha, beta, depth, is_end_search, clogs, search->board.get_legal(), strt, searching);
}

inline bool get_analysis_book_score(Board &board, int &score) {
#ifndef NO_BOOK
    if (book.contain(&board)) {
        score = -search_score_from_disc(book.get(board).value);
        return true;
    }
#endif
    return false;
}

Analyze_result first_nega_scout_analyze(Search *search, int alpha, int beta, const int depth, const bool is_end_search, const std::vector<Clog_result> clogs, int clog_depth, uint_fast8_t played_move, uint64_t strt, bool *searching) {
    const uint64_t tt_first_n_nodes = search->n_nodes;
    alpha = search_alpha_from_disc(alpha);
    beta = search_beta_from_disc(beta);
#ifdef EGAROUCID_NNUE_CALL_SAMPLE
    nnue_call_sample_root_empties.store(HW2 - search->n_discs, std::memory_order_relaxed);
#endif
    search->configure_move_ordering(depth, is_end_search);
    search->configure_pv_extension(depth, is_end_search);
    EGAROUCID_COUNT_SEARCH_NODE(search);
#if USE_SEARCH_STATISTICS
    ++search->n_nodes_discs[search->n_discs];
#endif
    Analyze_result res;
    res.played_move = played_move;
    // All members are initialized here: played_score / played_depth / played_probability were read uninitialized
    // when the played move was not searched (see below), and *_probability was not set for values taken from the book.
    res.played_score = SCORE_UNDEFINED;
    res.played_depth = -1;
    res.played_probability = 0;
    res.alt_score = -SEARCH_SCORE_INF;
    res.alt_move = MOVE_UNDEFINED;
    res.alt_depth = -1;
    res.alt_probability = 0;
    int g, first_alpha = alpha;
    uint64_t legal = search->board.get_legal();
    for (const Clog_result clog: clogs) {
        if (clog.pos == played_move) {
            res.played_score = search_score_from_disc(clog.val);
            res.played_depth = clog_depth;
            res.played_probability = 100;
        } else if (res.alt_score < search_score_from_disc(clog.val)) {
            res.alt_score = search_score_from_disc(clog.val);
            res.alt_move = clog.pos;
            res.alt_depth = clog_depth;
            res.alt_probability = 100;
            if (alpha < res.alt_score) {
                alpha = res.alt_score;
            }
        }
        legal &= ~(1ULL << clog.pos);
    }
    uint32_t hash_code = search->board.hash();
    // The played move is always searched (it is searched with the full window, so alpha / beta do not matter).
    // With the condition "alpha < beta", it was skipped when the clog search found another move which wins by 64
    // (alpha == beta == 64), and the result of the played move was left uninitialized.
    // A played move which is not a valid cell is not shifted (undefined behavior).
    if (is_valid_policy(played_move) && (legal & (1ULL << played_move))) {
        Flip flip;
        calc_flip(&flip, &search->board, played_move);
        search->move(&flip);
            if (get_analysis_book_score(search->board, res.played_score)) {
                res.played_depth = SEARCH_BOOK;
                res.played_probability = 100;
            } else{
                res.played_depth = depth;
                res.played_probability = SELECTIVITY_PERCENTAGE[search->mpc_level];
                res.played_score = -nega_scout_node(search, -SEARCH_SCORE_MAX, SEARCH_SCORE_MAX, depth - 1, false, LEGAL_UNDEFINED, is_end_search, SEARCH_NODE_PV, searching);
            }
        search->undo(&flip);
        legal ^= 1ULL << played_move;
    }
    if (alpha < beta && legal) {
        const int canput = pop_count_ull(legal);
        // std::vector<Flip_value> move_list(canput);
        Flip_value move_list[MAX_N_BRANCHES];
        int idx = 0;
        for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
            calc_flip_value(&move_list[idx], &search->board, cell);
            ++idx;
        }
        uint_fast8_t moves[N_TRANSPOSITION_MOVES] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
        transposition_table.get_moves_any_level(&search->board, hash_code, moves);
        move_list_evaluate(search, move_list, canput, moves, depth, alpha, beta, is_end_search, searching);
#if USE_YBWC_NEGASCOUT_ANALYZE
        if (search->use_multi_thread && depth - 1 >= ybwc_mid_ordering_min_depth(thread_pool.size() > 0)) {
            move_list_sort(move_list);
            bool book_used = false;
            search->move(&move_list[0].flip);
                book_used = get_analysis_book_score(search->board, g);
                if (!book_used) {
                    g = -nega_scout_node(search, -beta, -alpha, depth - 1, false, move_list[0].n_legal, is_end_search, SEARCH_NODE_PV, searching);
                }
            search->undo(&move_list[0].flip);
            move_list[0].flip.flip = 0;
            if (res.alt_score < g) {
                res.alt_score = g;
                res.alt_move = move_list[0].flip.pos;
                if (book_used) {
                    res.alt_depth = SEARCH_BOOK;
                } else {
                    res.alt_depth = depth;
                    res.alt_probability = SELECTIVITY_PERCENTAGE[search->mpc_level];
                }
                if (alpha < res.alt_score) {
                    alpha = res.alt_score;
                }
            }
            if (alpha < beta) {
                ybwc_search_young_brothers(search, &alpha, &beta, &res.alt_score, &res.alt_move, hash_code, depth, is_end_search, move_list, SEARCH_NODE_PV, true, searching);
            }
        } else{
#endif
            for (int move_idx = 0; move_idx < canput && *searching; ++move_idx) {
                swap_next_best_move(move_list, move_idx, canput);
                bool book_used = false;
                search->move(&move_list[move_idx].flip);
                    book_used = get_analysis_book_score(search->board, g);
                    if (!book_used) {
                        if (res.alt_score == -SEARCH_SCORE_INF) {
                            g = -nega_scout_node(search, -beta, -alpha, depth - 1, false, move_list[move_idx].n_legal, is_end_search, SEARCH_NODE_PV, searching);
                        } else{
                            g = -nega_alpha_ordering_nws(search, -alpha - 1, depth - 1, child_nws_hint(move_list[move_idx], is_end_search).with_expected(Nws_expected_node::cut), move_list[move_idx].n_legal, is_end_search, searching);
                            if (alpha < g && g < beta) {
                                g = -nega_scout_node(search, -beta, -g, depth - 1, false, move_list[move_idx].n_legal, is_end_search, SEARCH_NODE_PV, searching);
                            }
                        }
                    }
                search->undo(&move_list[move_idx].flip);
                if (res.alt_score < g) {
                    res.alt_score = g;
                    res.alt_move = move_list[move_idx].flip.pos;
                    if (book_used) {
                        res.alt_depth = SEARCH_BOOK;
                    } else{
                        res.alt_depth = depth;
                        res.alt_probability = SELECTIVITY_PERCENTAGE[search->mpc_level];
                    }
                    if (alpha < res.alt_score) {
                        if (beta <= res.alt_score) {
                            break;
                        }
                        alpha = res.alt_score;
                    }
                }
            }
#if USE_YBWC_NEGASCOUT_ANALYZE
        }
#endif
    }
    if (res.alt_score == -SEARCH_SCORE_INF) {
        res.alt_move = -1;
        res.alt_score = -SEARCH_SCORE_INF;
        res.alt_depth = -1;
        res.alt_probability = 0;
    }
    if (
#if !USE_DIM0_ONLY_EVALUATION
        !search->use_dim0_mpc_eval &&
#endif
        *searching && global_searching
    ) {
        int v, best_move;
        if (res.played_score >= res.alt_score) {
            v = res.played_score;
            best_move = res.played_move;
        } else{
            v = res.alt_score;
            best_move = res.alt_move;
        }
        transposition_table.reg(search, hash_code, depth, first_alpha, beta, v, best_move, search->n_nodes - tt_first_n_nodes);
    }
    res.played_score = search_score_to_disc(res.played_score);
    res.alt_score = search_score_to_disc(res.alt_score);
    return res;
}
