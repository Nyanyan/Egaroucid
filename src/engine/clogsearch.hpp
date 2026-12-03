/*
    Egaroucid Project

    @file clogsearch.hpp
        Clog search
        MPC (Multi-ProbCut) might cut a very bad move as a very good move.
        For example, with MPC, Egaroucid might be wiped out without clog search.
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
#include "search.hpp"
#include "thread_pool.hpp"
#include "util.hpp"
#include "stability.hpp"
#include "evaluate.hpp"
#include "level.hpp"
#include "transposition_table.hpp"
#include "move_ordering.hpp"

constexpr int CLOG_NOT_FOUND = -127 * SEARCH_SCORE_SCALE;

constexpr int CLOG_SEARCH_MAX_DEPTH = 5;

#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
// Each split adds its parent's flag; all tasks share the caller and deadline.
struct Clog_cancellation_context {
    Search_cancellation_context flags;
    const std::chrono::steady_clock::time_point *deadline;
};

inline bool clog_is_searching(bool *searching, const Clog_cancellation_context *context) {
    return global_searching && search_cancellation_load(searching) &&
        (context == nullptr || (is_searching(context->flags) &&
            (context->deadline == nullptr || std::chrono::steady_clock::now() < *context->deadline)));
}
#endif

#if USE_PARALLEL_CLOG_SEARCH
// Do parallel clog search until depth CLOG_SEARCH_SPLIT_DEPTH
constexpr int CLOG_SEARCH_SPLIT_DEPTH = 2;

/*
    @brief Structure for parallel clog search

    @param n_nodes              number of nodes seen
    @param val                  the score
*/
struct Parallel_clog_task {
    uint64_t n_nodes;
    int val;
};

#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
// Destroy this guard before the parent flags/context, even on an exception.
class Clog_task_group {
    std::vector<std::future<Parallel_clog_task>> &tasks;
    bool *searching;
public:
    Clog_task_group(std::vector<std::future<Parallel_clog_task>> &tasks, bool *searching, size_t capacity)
        : tasks(tasks), searching(searching) {
        tasks.reserve(capacity); // no allocation after a child has been submitted
    }
    Clog_task_group(const Clog_task_group &) = delete;
    Clog_task_group &operator=(const Clog_task_group &) = delete;
    ~Clog_task_group() {
        search_cancellation_store(searching, false);
        for (auto &task : tasks) {
            if (task.valid()) task.wait();
        }
    }
};
#endif

#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
int clog_search(Search *search, int depth, bool *searching, const Clog_cancellation_context *context = nullptr);
#else
int clog_search(Search *search, int depth, bool *searching);
#endif

/*
    @brief Wrapper for parallel clog search

    @param player               a bitboard representing the player
    @param opponent             a bitboard representing the opponent
    @param is_enduring          true if player is enduring from opponent's atack, else false
    @param depth                remaining depth
    @return search result in Parallel_clog_task structure
*/
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
Parallel_clog_task clog_do_task(uint64_t player, uint64_t opponent, int depth, bool *searching, const Clog_cancellation_context *context) {
#else
Parallel_clog_task clog_do_task(uint64_t player, uint64_t opponent, int depth, bool *searching) {
#endif
    Search search(player, opponent, MPC_100_LEVEL, true, false);
    Parallel_clog_task task;
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
    task.val = clog_search(&search, depth, searching, context);
#else
    task.val = clog_search(&search, depth, searching);
#endif
    task.n_nodes = search.n_nodes;
    return task;
}

/*
    @brief Try to do parallel clog search

    @param search               searching information
    @param canput               number of legal moves of parent node
    @param pv_idx               number of searched child nodes
    @param depth                remaining depth
    @param searching            used to stop searching
    @param parallel_tasks       if task splitted, push the task in this vector
    @return task splitted?
*/
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
inline bool clog_split(const Search *search, const int canput, const int pv_idx, int depth, bool *searching, std::vector<std::future<Parallel_clog_task>> &parallel_tasks, const Clog_cancellation_context *context) {
#else
inline bool clog_split(const Search *search, const int canput, const int pv_idx, int depth, bool *searching, std::vector<std::future<Parallel_clog_task>> &parallel_tasks) {
#endif
    if (thread_pool.get_n_idle() &&
        pv_idx < canput - 1 && 
        depth >= CLOG_SEARCH_SPLIT_DEPTH) {
            bool pushed;
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
            parallel_tasks.emplace_back(thread_pool.push(&pushed, std::bind(&clog_do_task, search->board.player, search->board.opponent, depth, searching, context)));
#else
            parallel_tasks.emplace_back(thread_pool.push(&pushed, std::bind(&clog_do_task, search->board.player, search->board.opponent, depth, searching)));
#endif
            if (!pushed) {
                parallel_tasks.pop_back();
            }
            return pushed;
    }
    return false;
}
#endif

/*
    @brief Main algorithm for clog search

    @param search               searching information
    @param depth                remaining depth
    @return best score
*/
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
int clog_search(Search *search, int depth, bool *searching, const Clog_cancellation_context *context) {
#else
int clog_search(Search *search, int depth, bool *searching) {
#endif
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
    if (!clog_is_searching(searching, context)) {
#else
    if (!global_searching) {
#endif
        return CLOG_NOT_FOUND;
    }
    ++search->n_nodes;
    if (depth == 0) {
        if (search->board.is_end()) {
            return search_score_from_disc(search->board.score_player());
        }
        return CLOG_NOT_FOUND;
    }
    int res = CLOG_NOT_FOUND;
    uint64_t legal = search->board.get_legal();
    if (legal == 0ULL) {
        search->pass();
            if (search->board.get_legal() == 0ULL) {
                res = search_score_from_disc(search->board.score_player());
            } else{
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
                res = clog_search(search, depth, searching, context);
#else
                res = clog_search(search, depth, searching);
#endif
            }
        search->pass();
        if (res != CLOG_NOT_FOUND) {
            return -res;
        }
        return CLOG_NOT_FOUND;
    }
    const int canput = pop_count_ull(legal);
    std::vector<Flip_value> move_list(canput);
    int idx = 0;
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        calc_flip_value(&move_list[idx], &search->board, cell);
        if (move_list[idx].flip.flip == search->board.opponent) {
            return SEARCH_SCORE_MAX;
        }
        ++idx;
    }
    uint_fast8_t moves[N_TRANSPOSITION_MOVES] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
    transposition_table.get_moves_any_level(&search->board, search->board.hash(), moves);
    move_list_evaluate(search, move_list, moves, depth, -SEARCH_SCORE_MAX, SEARCH_SCORE_MAX, false, searching);
    int g;
    bool uncertain_value_found = false;
    int beta = search_score_from_disc(HW2 - 2 * pop_count_ull(calc_stability(search->board.opponent, search->board.player)));
#if USE_PARALLEL_CLOG_SEARCH
    std::vector<std::future<Parallel_clog_task>> parallel_tasks;
    bool n_searching = true;
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
    const Clog_cancellation_context child_context{
        {searching, context != nullptr ? &context->flags : nullptr},
        context != nullptr ? context->deadline : nullptr};
    Clog_task_group task_group(parallel_tasks, &n_searching, canput);
#endif
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
    for (int move_idx = 0; move_idx < canput && res < beta && clog_is_searching(searching, context); ++move_idx) {
#else
    for (int move_idx = 0; move_idx < canput && res < beta && *searching; ++move_idx) {
#endif
        swap_next_best_move(move_list, move_idx, canput);
        search->move(&move_list[move_idx].flip);
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
            if (!clog_split(search, canput, move_idx, depth - 1, &n_searching, parallel_tasks, &child_context)) {
#else
            if (!clog_split(search, canput, move_idx, depth - 1, &n_searching, parallel_tasks)) {
#endif
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
                g = clog_search(search, depth - 1, searching, context);
#else
                g = clog_search(search, depth - 1, searching);
#endif
                if (g != CLOG_NOT_FOUND) {
                    res = std::max(res, -g);
                } else {
                    uncertain_value_found = true;
                }
            }
        search->undo(&move_list[move_idx].flip);
    }
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
    if (res < beta && clog_is_searching(searching, context)) {
#else
    if (res < beta && *searching) {
#endif
        Parallel_clog_task got_task;
        for (std::future<Parallel_clog_task> &task: parallel_tasks) {
            got_task = task.get();
            if (got_task.val != CLOG_NOT_FOUND) {
                res = std::max(res, -got_task.val);
            } else {
                uncertain_value_found = true;
            }
            search->n_nodes += got_task.n_nodes;
        }
    } else {
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
        search_cancellation_store(&n_searching, false);
#else
        n_searching = false;
#endif
        for (std::future<Parallel_clog_task> &task: parallel_tasks) {
            search->n_nodes += task.get().n_nodes;
        }
    }
#else
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
    for (int move_idx = 0; move_idx < canput && res < beta && clog_is_searching(searching, context); ++move_idx) {
#else
    for (int move_idx = 0; move_idx < canput && res < beta && *searching && global_searching; ++move_idx) {
#endif
        swap_next_best_move(move_list, move_idx, canput);
        search->move(&move_list[move_idx].flip);
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
            g = clog_search(search, depth - 1, searching, context);
#else
            g = clog_search(search, depth - 1, searching);
#endif
        search->undo(&move_list[move_idx].flip);
        if (g != CLOG_NOT_FOUND) {
            res = std::max(res, -g);
        } else {
            uncertain_value_found = true;
        }
    }
#endif
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
    if (res < beta && !clog_is_searching(searching, context)) {
#else
    if (res < beta && (!(*searching) || !global_searching)) {
#endif
        // The search was stopped before all moves were searched.
        // res is the best of the moves searched so far (the other moves can be better), so it must not be returned as the exact value.
        return CLOG_NOT_FOUND;
    }
    if (uncertain_value_found && res < beta) {
        res = CLOG_NOT_FOUND;
    }
    return res;
}

/*
    @brief Wrapper of clog search algorithm for convenience

    @param board                a board to solve
    @param n_nodes              number of nodes visited
    @return vector of all moves and scores that leads early game over
*/
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
std::vector<Clog_result> first_clog_search(Board board, uint64_t *n_nodes, int depth, uint64_t legal, bool *searching, const Clog_cancellation_context *context = nullptr) {
#else
std::vector<Clog_result> first_clog_search(Board board, uint64_t *n_nodes, int depth, uint64_t legal, bool *searching) {
#endif
    Search search(&board, MPC_100_LEVEL, true, false);
    std::vector<Clog_result> res;
    Flip flip;
    int g;
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
    for (uint_fast8_t cell = first_bit(&legal); legal && clog_is_searching(searching, context); cell = next_bit(&legal)) {
#else
    for (uint_fast8_t cell = first_bit(&legal); legal && *searching && global_searching; cell = next_bit(&legal)) {
#endif
        calc_flip(&flip, &search.board, cell);
        search.move(&flip);
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
            g = clog_search(&search, depth - 1, searching, context);
#else
            g = clog_search(&search, depth - 1, searching);
#endif
#if IS_GGS_TOURNAMENT && IS_GGS_3MIN && defined(EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP) && EGAROUCID_GGS3_LOW_CLOCK_MOVE_CAP == 1
            if (g != CLOG_NOT_FOUND && clog_is_searching(searching, context)) {
#else
            if (g != CLOG_NOT_FOUND) {
#endif
                Clog_result result;
                result.pos = cell;
                result.val = search_score_to_disc(-g);
                res.emplace_back(result);
            }
        search.undo(&flip);
    }
    *n_nodes = search.n_nodes;
    return res;
}
