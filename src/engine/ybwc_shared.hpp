/*
    Egaroucid Project
    Persistent YBWC workers sharing the remaining siblings and search window.
    SPDX-License-Identifier: GPL-3.0-or-later
*/
#pragma once

#include <cstddef>
#include <cstring>
#include <type_traits>
#include "ybwc_split_point.hpp"
#include "ybwc_join_priority.hpp"

// Immutable seed / private helper copy. The compact option keeps the current
// pattern slot and NNUE anchor/chain; the live option keeps slots 0..current.
inline void ybwc_copy_search(Search *dst, const Search &src) {
#if YBWC_LIVE_SEARCH_COPY || EGAROUCID_YBWC_COMPACT_SEARCH_COPY
    static_assert(std::is_trivially_copyable_v<Search> && std::is_standard_layout_v<Search>, "a split copies Search byte by byte");
#if defined(__clang__)
    #pragma clang diagnostic push
    #pragma clang diagnostic ignored "-Winvalid-offsetof"
#endif
    constexpr std::size_t eval_begin = offsetof(Search, eval);
#if defined(__clang__)
    #pragma clang diagnostic pop
#endif
    constexpr std::size_t eval_end = eval_begin + sizeof(Eval_search);
    std::memcpy(static_cast<void *>(dst), static_cast<const void *>(&src), eval_begin);
    std::memcpy(reinterpret_cast<char *>(dst) + eval_end, reinterpret_cast<const char *>(&src) + eval_end, sizeof(Search) - eval_end);
#if EGAROUCID_YBWC_COMPACT_SEARCH_COPY
    copy_eval_search_compact(&dst->eval, src.eval);
#else
    copy_eval_search_live(&dst->eval, src.eval);
#endif
#else
    *dst = src;
#endif
}

// Everything a helper or a joiner needs to search the moves of a split. It
// lives in the owner's frame, which outlives every worker of the split.
struct Ybwc_join_context {
    const Search *seed;
    Flip_value *moves;
    int depth;
    bool is_end_search;
    bool pv;
    Search_node_type node_type;
    const Search_cancellation_context *cancellation;
    int move_offset = 0;
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
    Pv_parallel_trace *pv_trace = nullptr;
#endif
};

// Each worker owns its Search and one claimed move at a time. The move list
// stays immutable until every worker has retired.
inline void ybwc_shared_worker(
    Search *search, Ybwc_split_point &split, Flip_value *moves, int depth,
    bool is_end_search, bool pv, Search_node_type node_type,
    const Search_cancellation_context &cancellation, bool helper,
    Ybwc_split_point::Work first = {}
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
    , Pv_parallel_trace *pv_trace = nullptr
#endif
    , int move_offset = 0, const Ybwc_split_point *waiting = nullptr
#if EGAROUCID_YBWC_COST_STATS
    , uint64_t dispatched = 0, uint64_t dispatch_copy_ns = 0
#endif
) {
    auto work = waiting && !waiting->has_running_workers() ? Ybwc_split_point::Work{} : (first ? first : split.take());
#if EGAROUCID_YBWC_COST_STATS
    if (dispatched && work && global_searching && is_searching(cancellation)) {
        ybwc_cost_dispatch(dispatched);
        ybwc_cost_add(YBWC_COST_DISPATCH_COPY, dispatch_copy_ns);
    } else if (dispatched) {
        ybwc_cost_add(YBWC_COST_DISPATCH_EMPTY, 0);
        ybwc_cost_slept = false; ybwc_cost_spun = false;
    }
#endif
    while (work && global_searching && is_searching(cancellation)) {
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
        const auto elsewhere_start = waiting ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        struct Move_stats {
            Search *search;
            Ybwc_split_point &split;
            int ordinal;
            uint64_t before;
            uint64_t wasted_before;
            ~Move_stats() { split.record_early_nodes(ordinal, search->n_nodes - before,
                search->n_ybwc_wasted - wasted_before); }
        } move_stats{search, split, work.ordinal, search->n_nodes, search->n_ybwc_wasted};
#endif
        const Flip_value &move = moves[work.move_index];
        const bool end_move = ybwc_use_endsearch_move(search, depth - 1, is_end_search);
        const Nws_node_hint hint = pv
            ? child_nws_hint(move, is_end_search).with_expected(Nws_expected_node::cut)
            : child_nws_hint(move, is_end_search);
        ybwc_move_child(search, &move.flip, end_move);
        int g;
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
        Pv_parallel_work *pv_work = pv_trace ? &pv_trace->work[work.ordinal - 1] : nullptr;
        uint64_t pv_start = search->n_nodes;
        if (pv_work) pv_work->pos = move.flip.pos;
#endif
        const int reduction = !pv && (USE_MID_LMR_ALL_PATHS || !helper)
            ? mid_nws_lmr_reduction(search, depth, move_offset + work.ordinal - (split.is_early_all() ? 1 : 0), is_end_search) : 0;
        g = -nega_alpha_ordering_nws(search, -work.alpha - 1, depth - 1 - reduction,
            hint, move.n_legal, is_end_search, cancellation);
        if (reduction && g > work.alpha && is_searching(cancellation)) {
            g = -nega_alpha_ordering_nws(search, -work.alpha - 1, depth - 1,
                hint, move.n_legal, is_end_search, cancellation);
        }

        auto bound = g <= work.alpha ? Ybwc_split_point::Bound::upper : Ybwc_split_point::Bound::lower;
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
        if (pv_work) (g > work.alpha ? pv_work->high : pv_work->low) += search->n_nodes - pv_start;
#endif
        if (pv) {
            while (g > work.alpha && g < split.beta() && global_searching && is_searching(cancellation)) {
                const int current_alpha = split.alpha();
                if (g <= current_alpha) {
                    // A different sibling improved alpha while this one was
                    // running. Its old lower bound cannot eliminate this move.
                    work.alpha = current_alpha;
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
                    pv_start = search->n_nodes;
#endif
                    g = -nega_alpha_ordering_nws(search, -work.alpha - 1, depth - 1,
                        hint, move.n_legal, is_end_search, cancellation);
                    bound = g <= work.alpha ? Ybwc_split_point::Bound::upper : Ybwc_split_point::Bound::lower;
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
                    if (pv_work) (g > work.alpha ? pv_work->high : pv_work->low) += search->n_nodes - pv_start;
#endif
                } else {
                    // The completed probe proved g as this move's lower bound.
                    // Endsearch-only move updates did not update eval features,
                    // whereas full-window search needs those features again.
                    if (end_move) {
                        ybwc_undo_child(search, &move.flip, true);
                        search->move(&move.flip);
                    }
                    // Pass the whole chain: the split's own flag is not
                    // cleared when an ancestor search is stopped.
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
                    pv_start = search->n_nodes;
#endif
                    g = -nega_scout_node(search, -split.beta(), -g, depth - 1,
                        false, move.n_legal, is_end_search, search_child_node_type(node_type),
                        cancellation);
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
                    if (pv_work) { pv_work->wide += search->n_nodes - pv_start; ++pv_work->researches; }
#endif
                    if (end_move) {
                        search->undo(&move.flip);
                        ybwc_move_child(search, &move.flip, true);
                    }
                    bound = g >= split.beta() ? Ybwc_split_point::Bound::lower : Ybwc_split_point::Bound::exact;
                    break;
                }
            }
        }
        ybwc_undo_child(search, &move.flip, end_move);
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
        if (waiting) {
            const uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - elsewhere_start).count();
            auto old = ybwc_stats_elsewhere_move_max_ns.load(std::memory_order_relaxed);
            while (old < ns && !ybwc_stats_elsewhere_move_max_ns.compare_exchange_weak(old, ns, std::memory_order_relaxed)) {}
        }
#endif
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
        if (pv_work) pv_work->value = g;
#endif
        if (!global_searching || !is_searching(cancellation)) break;
        // Undefined values can be negated while propagating out of a search;
        // they are never a bound even if the immediate local flag is still set.
        if (g < -SEARCH_SCORE_MAX || g > SEARCH_SCORE_MAX) {
            split.cancel();
            break;
        }
        const bool published = split.publish(work, g, move.flip.pos, bound);
        if (!published && split.searching()) {
            // Every fail-high below beta must have been fully re-searched.
            std::terminate();
        }
        if (waiting && !waiting->has_running_workers()) break;
        work = split.take();
    }
}

// Searches moves of split on a copy of its seed until none are left, then
// retires from the split. Used for helpers and joiners alike.
inline void ybwc_run_shared_worker(Ybwc_split_point &split, const Ybwc_join_context &context,
    const Ybwc_split_point *waiting = nullptr
#if EGAROUCID_YBWC_COST_STATS
    , uint64_t dispatched = 0
#endif
) {
    uint64_t nodes;
    {
        const Ybwc_current_split_scope scope(&split);
        Search local;
#if EGAROUCID_YBWC_COST_STATS
        const uint64_t copy_start = ybwc_cost_now();
#endif
        ybwc_copy_search(&local, *context.seed);
#if EGAROUCID_YBWC_COST_STATS
        const auto copy_ns = ybwc_cost_now() - copy_start;
        ybwc_cost_add(YBWC_COST_HELPER_COPY, copy_ns);
        ybwc_cost_search_bytes.store(sizeof(Search), std::memory_order_relaxed);
        if (!dispatched) { ybwc_cost_slept = false; ybwc_cost_spun = false; }
#endif
        local.n_nodes = 0;
        // An unrelated helper must never wait on nested parallel work: that
        // could create a cycle between two owners helping each other.
        if (waiting) local.use_multi_thread = false;
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
        local.n_ybwc_wasted = 0;
#endif
        ybwc_shared_worker(&local, split, context.moves, context.depth, context.is_end_search,
            context.pv, context.node_type, *context.cancellation, true, {}
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
            , context.pv_trace
#endif
            , context.move_offset, waiting
#if EGAROUCID_YBWC_COST_STATS
            , dispatched, copy_ns
#endif
        );
        nodes = local.n_nodes;
    }
    split.worker_done(nodes);
}

// Workers a split may have at once, the owner included.
inline int ybwc_join_max_workers(const Ybwc_split_point &split) {
    const auto *context = static_cast<const Ybwc_join_context *>(split.join_context());
    return context != nullptr && !context->is_end_search ? YBWC_MID_JOIN_MAX_WORKERS : YBWC_JOIN_MAX_WORKERS;
}

// Requires split's mutex.
template <typename Claim>
inline bool ybwc_try_admit_joiner_locked(Ybwc_split_point &split, Claim &claim) {
    return split.try_admit_joiner_locked(ybwc_join_max_workers(split), claim);
}

// Requires node's mutex. Children come before grandchildren, so a joiner
// prefers the largest subtrees still being searched below node.
template <typename Claim>
inline Ybwc_split_point *ybwc_find_joinable_locked(Ybwc_split_point &node, int levels, Claim &claim) {
    for (Ybwc_split_point *child = node.first_child_locked(); child; child = child->next_sibling_locked()) {
        std::lock_guard lock(child->mutex());
        if (ybwc_try_admit_joiner_locked(*child, claim)) return child;
    }
    if (levels <= 1) return nullptr;
    for (Ybwc_split_point *child = node.first_child_locked(); child; child = child->next_sibling_locked()) {
        std::lock_guard lock(child->mutex());
        if (Ybwc_split_point *found = ybwc_find_joinable_locked(*child, levels - 1, claim)) return found;
    }
    return nullptr;
}

// Lets the owner of split, which is only waiting for its helpers, search
// moves of a split below them. It returns once that split has no moves
// left for it. Every result the owner waits for depends on that subtree,
// so helping never delays the owner beyond its own completion.
inline bool ybwc_help_descendant(Ybwc_split_point &split) {
#if EGAROUCID_YBWC_COST_STATS
    Ybwc_cost_timer scan_timer(YBWC_COST_SCAN);
#endif
    Ybwc_split_point *target;
    auto no_claim = [](const void *) { return true; };
    {
        std::lock_guard lock(split.mutex());
#if EGAROUCID_YBWC_JOIN_PRIORITY
        auto scan = [&](auto &visit) { return ybwc_visit_descendants_locked(split, YBWC_JOIN_MAX_LEVELS, visit); };
        auto limit = [](const Ybwc_split_point &s) { return ybwc_join_max_workers(s); };
        auto eligible = [](const void *) { return true; };
        target = ybwc_choose_priority(scan, limit, eligible, no_claim);
#else
        target = ybwc_find_joinable_locked(split, YBWC_JOIN_MAX_LEVELS, no_claim);
#endif
    }
    if (target == nullptr) return false;
#if EGAROUCID_YBWC_COST_STATS
    scan_timer.stop();
#endif
    YBWC_IDLE_COUNT(ybwc_shared_joins);
    ybwc_run_shared_worker(*target, *static_cast<const Ybwc_join_context *>(target->join_context()));
    return true;
}

#if EGAROUCID_YBWC_OWNER_ELSEWHERE_DEPTH > 0
inline bool ybwc_help_elsewhere(Ybwc_split_point &waiting) {
    Ybwc_split_point *target = nullptr;
    auto visit = [&](Ybwc_split_point &s) {
        const auto *c = static_cast<const Ybwc_join_context *>(s.join_context());
        if (!c || c->depth - 1 > EGAROUCID_YBWC_OWNER_ELSEWHERE_DEPTH || !waiting.has_running_workers()) return false;
        return s.try_admit_joiner_locked(ybwc_join_max_workers(s));
    };
    {
        std::lock_guard registry_lock(ybwc_root_registry.mutex());
        for (int i = 0; i < ybwc_root_registry.size_locked() && !target; ++i) {
            auto *root = ybwc_root_registry.at_locked(i);
            std::lock_guard lock(root->mutex());
            if (visit(*root)) target = root;
            else target = ybwc_visit_descendants_locked(*root, YBWC_JOIN_MAX_LEVELS, visit);
        }
    }
    if (!target) return false;
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
    ybwc_stats_owner_elsewhere.fetch_add(1, std::memory_order_relaxed);
#endif
    ybwc_run_shared_worker(*target, *static_cast<const Ybwc_join_context *>(target->join_context()), &waiting);
    return true;
}
#endif

#if USE_YBWC_IDLE_JOIN
inline int ybwc_split_task_limit(const Ybwc_join_context &context) {
    return context.is_end_search ? YBWC_END_MAX_SPLIT_TASKS : context.seed->mid_split_task_limit;
}

#if EGAROUCID_YBWC_ALL_SPLIT_STATS
// Called with the registry lock. Traverse the full tree for pending work;
// only the first 16 levels count as reachable for the actual idle joiner.
inline void ybwc_sample_split_locked(Ybwc_split_point &s, int level, bool &pending, bool &joinable) {
    if (s.has_unstarted_locked()) {
        pending = true;
        const auto *c = static_cast<const Ybwc_join_context *>(s.join_context());
        if (level <= YBWC_JOIN_MAX_LEVELS && s.can_admit_joiner_locked(ybwc_join_max_workers(s)) &&
            thread_pool.can_claim_idle_worker(c->seed->thread_id, ybwc_split_task_limit(*c))) joinable = true;
    }
    for (auto *child = s.first_child_locked(); child; child = child->next_sibling_locked()) {
        std::lock_guard lock(child->mutex());
        ybwc_sample_split_locked(*child, level + 1, pending, joinable);
    }
}
#endif

// Run by an idle pool worker before it sleeps: joins a split anywhere in the
// registered trees, like a helper pushed there late. Without it, a split
// created while every thread was busy keeps its unclaimed moves for its own
// few workers even after other threads become free.
inline bool ybwc_idle_join() noexcept {
#if EGAROUCID_YBWC_COST_STATS
    Ybwc_cost_timer scan_timer(YBWC_COST_SCAN);
#endif
    const Ybwc_join_context *context = nullptr;
    auto claim = [&context](const void *join_context) {
        const auto *c = static_cast<const Ybwc_join_context *>(join_context);
        if (!thread_pool.claim_idle_worker(c->seed->thread_id, ybwc_split_task_limit(*c))) return false;
        context = c;
        return true;
    };
    Ybwc_split_point *target = nullptr;
    {
        std::lock_guard registry_lock(ybwc_root_registry.mutex());
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
        bool pending = false, joinable = false;
        for (int i = 0; i < ybwc_root_registry.size_locked(); ++i) {
            auto *root = ybwc_root_registry.at_locked(i);
            std::lock_guard lock(root->mutex());
            ybwc_sample_split_locked(*root, 0, pending, joinable);
        }
        const int category = pending ? (joinable ? 2 : 3) :
            (ybwc_stats_unshared_pending.load(std::memory_order_relaxed) > 0 ? 1 : 0);
        ybwc_stats_idle_samples[category].fetch_add(1, std::memory_order_relaxed);
#endif
#if EGAROUCID_YBWC_JOIN_PRIORITY
        auto scan = [&](auto &visit) -> Ybwc_split_point * {
            for (int i = 0; i < ybwc_root_registry.size_locked(); ++i) {
                auto *root = ybwc_root_registry.at_locked(i);
                std::lock_guard lock(root->mutex());
                if (visit(*root)) return root;
                if (auto *found = ybwc_visit_descendants_locked(*root, YBWC_JOIN_MAX_LEVELS, visit)) return found;
            }
            return nullptr;
        };
        auto limit = [](const Ybwc_split_point &s) { return ybwc_join_max_workers(s); };
        auto eligible = [](const void *v) {
            const auto *c = static_cast<const Ybwc_join_context *>(v);
            return thread_pool.can_claim_idle_worker(c->seed->thread_id, ybwc_split_task_limit(*c));
        };
        target = ybwc_choose_priority(scan, limit, eligible, claim);
#else
        for (int i = 0; i < ybwc_root_registry.size_locked() && target == nullptr; ++i) {
            Ybwc_split_point *root = ybwc_root_registry.at_locked(i);
            std::lock_guard lock(root->mutex());
            if (ybwc_try_admit_joiner_locked(*root, claim)) {
                target = root;
            } else {
                target = ybwc_find_joinable_locked(*root, YBWC_JOIN_MAX_LEVELS, claim);
            }
        }
#endif
#if EGAROUCID_YBWC_ADAPTIVE_CAP > 0
        if (target == nullptr && thread_pool.get_n_idle() > 0) {
            auto visit = [&](Ybwc_split_point &s) {
                const auto *c = static_cast<const Ybwc_join_context *>(s.join_context());
                const int cap = c && !c->is_end_search ? 2 * EGAROUCID_YBWC_ADAPTIVE_CAP : EGAROUCID_YBWC_ADAPTIVE_CAP;
                return s.try_admit_joiner_locked(std::max(cap, ybwc_join_max_workers(s)), claim);
            };
            for (int i = 0; i < ybwc_root_registry.size_locked() && !target; ++i) {
                auto *root = ybwc_root_registry.at_locked(i);
                std::lock_guard lock(root->mutex());
                if (visit(*root)) target = root;
                else target = ybwc_visit_descendants_locked(*root, YBWC_JOIN_MAX_LEVELS, visit);
            }
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
            if (target) ybwc_stats_cap_joins.fetch_add(1, std::memory_order_relaxed);
#endif
        }
#endif
    }
    if (target == nullptr) return false;
#if EGAROUCID_YBWC_COST_STATS
    scan_timer.stop();
#endif
    YBWC_IDLE_COUNT(ybwc_idle_joins);
    // A notification wakes one idle thread. Wake the next one in case more
    // work is left for it.
    thread_pool.notify_idle_work();
    // target and context may be gone once this worker has retired.
    const thread_id_t thread_id = context->seed->thread_id;
    const int task_limit = ybwc_split_task_limit(*context);
    ybwc_run_shared_worker(*target, *context);
    thread_pool.release_idle_worker(thread_id, task_limit);
    return true;
}

inline void ybwc_notify_idle_join() {
    thread_pool.notify_idle_work();
}

// Not inline: an unused inline variable need not be initialized at all.
static const bool ybwc_idle_join_installed = [] {
    thread_pool.set_idle_work(&ybwc_idle_join);
    ybwc_joinable_notifier.store(&ybwc_notify_idle_join, std::memory_order_relaxed);
    ybwc_root_registry_enabled.store(true, std::memory_order_relaxed);
    return true;
}();
#endif

inline bool ybwc_search_shared(
    Search *search, int *alpha, int beta, int *value, int *best_move,
    int depth, bool is_end_search, Flip_value *moves, int count,
    Search_node_type node_type, bool pv, const Search_cancellation_context &parent
    PV_STATS_PARENT_PARAM
#if EGAROUCID_YBWC_ALL_SPLIT
    , bool early_all = false
#endif
#if EGAROUCID_YBWC_JOIN_PRIORITY
    , bool predicted_all = false
#endif
    , int late_min = 0, int move_offset = 0
) {
    if (!global_searching || !is_searching(parent)) return false;
#if USE_YBWC_HELPFUL_MASTER
    // Without free helpers the moves would be searched serially, invisible to
    // an owner above that has nothing to do but wait for this subtree. Share
    // them with that owner instead.
    const bool waiting_owner_above = ybwc_current_split != nullptr &&
        ybwc_current_split->has_waiting_owner(YBWC_JOIN_MAX_LEVELS);
#else
    constexpr bool waiting_owner_above = false;
#endif
    if (thread_pool.get_n_idle() <= 0 && !waiting_owner_above) return false;
#if EGAROUCID_YBWC_COST_STATS
    Ybwc_cost_timer create_timer(YBWC_COST_CREATE);
    const uint64_t nodes_before = search->n_nodes;
#endif
    Ybwc_split_point split(*alpha, beta, *value, *best_move, pv);
#if EGAROUCID_YBWC_JOIN_PRIORITY
    split.set_join_priority(depth, predicted_all);
#endif
#if EGAROUCID_YBWC_ALL_SPLIT
    split.set_early_all(early_all);
#endif
    for (int i = 0; i < count; ++i) if (moves[i].flip.flip) split.add_move(i);
    const int child_depth = depth - 1;
    const int min_younger = is_end_search
        ? (YBWC_END_MIN_REMAINING_MOVES > 0 ? YBWC_END_MIN_REMAINING_MOVES
            : (child_depth <= YBWC_END_LOW_DEPTH_N_YOUNGER_CHILD_MAX_DEPTH
                ? YBWC_END_LOW_DEPTH_N_YOUNGER_CHILD : YBWC_END_N_YOUNGER_CHILD))
        : (child_depth <= YBWC_MID_LOW_DEPTH_N_YOUNGER_CHILD_MAX_DEPTH
            ? YBWC_MID_LOW_DEPTH_N_YOUNGER_CHILD : YBWC_MID_N_YOUNGER_CHILD);
    if (late_min ? split.move_count() < late_min : split.move_count() <= min_younger) return false;

    // Reserve work for the parent before helpers can claim the remaining moves.
    const auto parent_work = split.take();
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
    const uint64_t wasted_before = search->n_ybwc_wasted;
#endif
    Search seed;
#if EGAROUCID_YBWC_COST_STATS
    const uint64_t seed_copy_start = ybwc_cost_now();
#endif
    ybwc_copy_search(&seed, *search);
#if EGAROUCID_YBWC_COST_STATS
    ybwc_cost_add(YBWC_COST_SEED_COPY, ybwc_cost_now() - seed_copy_start);
#endif
    const Search_cancellation_context cancellation{split.cancellation_flag(), &parent};
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
    Pv_parallel_trace pv_trace;
#endif
    const Ybwc_join_context join_context{&seed, moves, depth, is_end_search, pv, node_type, &cancellation, move_offset
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
        , pv && pv_parent ? &pv_trace : nullptr
#endif
    };
    split.set_join_context(&join_context, YBWC_JOIN_MIN_FAIL_LOW);
    const int task_limit = is_end_search ? YBWC_END_MAX_SPLIT_TASKS : search->mid_split_task_limit;
    const int helper_limit = std::min(3, split.move_count() - 1);
    int submitted = 0;
#if EGAROUCID_YBWC_COST_STATS
    uint64_t dispatch_time[3]{};
#endif
    for (int i = 0; i < helper_limit && split.searching(); ++i) {
        bool pushed = false;
        auto task = [&
#if EGAROUCID_YBWC_COST_STATS
            , i
#endif
        ]() noexcept {
            try {
                ybwc_run_shared_worker(split, join_context, nullptr
#if EGAROUCID_YBWC_COST_STATS
                    , dispatch_time[i]
#endif
                );
            } catch (...) { std::terminate(); }
        };
        split.register_worker();
#if EGAROUCID_YBWC_COST_STATS
        dispatch_time[i] = ybwc_cost_now();
#endif
        if (task_limit == THREAD_SIZE_INF) {
            auto ignored = thread_pool.push(search->thread_id, &pushed, task);
        } else {
            auto ignored = thread_pool.push(search->thread_id, task_limit, &pushed, task);
        }
        if (!pushed) {
            split.unregister_worker();
            break;
        }
        ++submitted;
    }
    if (!submitted && !waiting_owner_above) return false;
    YBWC_IDLE_COUNT(ybwc_shared_splits);
#if YBWC_IDLE_PROFILE
    ybwc_shared_helpers.fetch_add(submitted, std::memory_order_relaxed);
#endif
    split.link_to(ybwc_current_split);
#if EGAROUCID_YBWC_COST_STATS
    ybwc_cost_splits.fetch_add(1, std::memory_order_relaxed);
    create_timer.stop();
#endif
    {
        const Ybwc_current_split_scope scope(&split);
        ybwc_shared_worker(search, split, moves, depth, is_end_search, pv, node_type, cancellation, false, parent_work
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
            , join_context.pv_trace
#endif
            , move_offset
        );
        // Every move has been handed out; only helpers and joiners remain.
#if USE_YBWC_HELPFUL_MASTER
        // Set before the first look for work: a descendant that becomes
        // joinable afterwards wakes this owner, so it never sleeps past it.
        split.set_owner_waiting(true);
#endif
        for (;;) {
            const uint32_t seen = split.wake_sequence();
            if (!split.has_running_workers()) break;
#if USE_YBWC_HELPFUL_MASTER
            {
                YBWC_IDLE_SCOPE(YBWC_IDLE_OWNER_HELP);
                if (ybwc_help_descendant(split)) continue;
#if EGAROUCID_YBWC_OWNER_ELSEWHERE_DEPTH > 0
                if (ybwc_help_elsewhere(split)) continue;
#endif
            }
#endif
            YBWC_IDLE_SCOPE(YBWC_IDLE_OWNER_SLEEP);
            split.wait_wake(seen);
        }
#if USE_YBWC_HELPFUL_MASTER
        split.set_owner_waiting(false);
#endif
    }
    split.unlink();
    // Helpers may still be returning from their final access to split.
    {
        YBWC_IDLE_SCOPE(YBWC_IDLE_RETIRE);
        split.wait_retired();
    }
    search->n_nodes += split.worker_nodes();
#if EGAROUCID_YBWC_COST_STATS
    ybwc_cost_subtree(is_end_search, child_depth, search->n_nodes - nodes_before);
#endif
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
    search->n_ybwc_wasted = wasted_before + split.collect_early_stats();
#endif
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES)
    if (pv && pv_parent) pv_parent->parallel(pv_trace);
#endif
    const auto result = split.result();
    *value = result.value;
    *best_move = result.best_move;
    if (pv) *alpha = result.alpha;
    for (int i = 0; i < count; ++i) {
        if (result.completed & (uint64_t{1} << i)) moves[i].flip.flip = 0;
    }
    return true;
}
