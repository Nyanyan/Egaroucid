// Compile-time experiments for the value term of deep move ordering.
#pragma once
#include <algorithm>
#include <array>
#include "setting.hpp"

#ifdef EGAROUCID_MO_METADATA
struct Mo_ordering_scope {
    bool previous;
    static inline thread_local bool use_r1 = false;
    Mo_ordering_scope(bool pv, bool end, int depth, const uint_fast8_t *moves, bool pv_node = true) : previous(use_r1) {
        bool allowed = !end && EGAROUCID_MO_NNUE_MIN_DEPTH > 0 && depth >= EGAROUCID_MO_NNUE_MIN_DEPTH;
#ifdef EGAROUCID_MO_NNUE_ONLY_NO_TT_MOVE
        allowed &= moves[0] == MOVE_UNDEFINED;
#endif
#ifdef EGAROUCID_MO_NNUE_PV_ONLY
        allowed &= pv && pv_node;
#else
        allowed &= !pv;
#endif
        use_r1 = allowed && EGAROUCID_MO_NNUE_CLOSE_M == 0;
    }
    ~Mo_ordering_scope() { use_r1 = previous; }
};

inline int mo_value_term(int value, int weight) {
    return (SEARCH_SCORE_MAX - value) * weight / SEARCH_SCORE_SCALE;
}

// Match swap_next_best_move, including its tie behavior.
inline void mo_sort_indices(int *indices, int n, const int *scores) {
    for (int i = 0; i < n; ++i) {
        int best = i;
        for (int j = i + 1; j < n; ++j)
            if (scores[indices[best]] < scores[indices[j]]) best = j;
        std::swap(indices[i], indices[best]);
    }
}

// TT moves keep their fixed priority. R2 selects the first m other children,
// tests the range of their value terms in discs, then permutes only those slots.
// Shared by production R2 and the diagnostic counterfactuals.
inline bool mo_close_top(const Flip_value *list, int n, const uint_fast8_t *moves,
                         int m, int delta, int *indices, int *scores) {
    int count = 0;
    for (int i = 0; i < n; ++i) {
        scores[i] = list[i].value;
        if (list[i].flip.flip && list[i].flip.pos != moves[0] && list[i].flip.pos != moves[1])
            indices[count++] = i;
    }
    if (count < m) return false;
    mo_sort_indices(indices, count, scores);
    int lo = SEARCH_SCORE_INF, hi = -SEARCH_SCORE_INF;
    for (int j = 0; j < m; ++j) {
        const int value = list[indices[j]].mo_value;
        if (value == SEARCH_SCORE_UNDEFINED) return false;
        lo = std::min(lo, value);
        hi = std::max(hi, value);
    }
    return hi - lo <= delta * SEARCH_SCORE_SCALE;
}

inline void mo_apply_close(Search *search, Flip_value *list, int n, const uint_fast8_t *moves,
                           int depth, bool end, bool pv) {
#if EGAROUCID_MO_NNUE_MIN_DEPTH > 0 && EGAROUCID_MO_NNUE_CLOSE_M > 0
    if (end || pv || depth < EGAROUCID_MO_NNUE_MIN_DEPTH) return;
#ifdef EGAROUCID_MO_NNUE_ONLY_NO_TT_MOVE
    if (moves[0] != MOVE_UNDEFINED) return;
#endif
    constexpr int m = EGAROUCID_MO_NNUE_CLOSE_M;
    int indices[MAX_N_BRANCHES], scores[MAX_N_BRANCHES];
    if (!mo_close_top(list, n, moves, m, EGAROUCID_MO_NNUE_CLOSE_DELTA, indices, scores)) return;
    for (int j = 0; j < m; ++j) {
        auto &child = list[indices[j]];
        search->move(&child.flip);
        const int value = mid_evaluate_nnue<SEARCH_SCORE_SCALE>(search);
        search->undo(&child.flip);
        scores[indices[j]] += mo_value_term(value, child.mo_weight) - mo_value_term(child.mo_value, child.mo_weight);
        child.mo_value = value;
        child.static_eval = value;
    }
    // Use strict ordinal scores to preserve the selected slots even on ties.
    int all[MAX_N_BRANCHES], baseline[MAX_N_BRANCHES];
    for (int i = 0; i < n; ++i) { all[i] = i; baseline[i] = list[i].value; }
    mo_sort_indices(all, n, baseline);
    mo_sort_indices(indices, m, scores);
    int next = 0;
    for (int rank = 0; rank < n; ++rank) {
        const int old = all[rank];
        if (list[old].flip.flip && list[old].flip.pos != moves[0] && list[old].flip.pos != moves[1] && next < m)
            all[rank] = indices[next++];
    }
    for (int rank = 0; rank < n; ++rank) list[all[rank]].value = n - rank;
#endif
}
#endif
