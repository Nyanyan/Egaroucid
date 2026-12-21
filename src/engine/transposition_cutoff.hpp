/*
    Egaroucid Project

    @file transposition_cutoff.hpp
        Transposition Cutoff + Enhanced Transposition Cutoff
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/
#pragma once
#include "setting.hpp"
#include "search.hpp"
#include "transposition_table.hpp"
#include "move_ordering.hpp"

constexpr int MID_ETC_DEPTH = 16;
// From 8 instead of 16, the midgame took 0.94 times the time with 28
// threads. Keep MID_ETC_DEPTH_NWS a constant: the preprocessor conditions
// on it in midsearch_nws.hpp must keep the flip == 0 checks of the shallow
// NWS.
#ifndef EGAROUCID_MID_ETC_DEPTH_NWS
#define EGAROUCID_MID_ETC_DEPTH_NWS 8
#endif
constexpr int MID_ETC_DEPTH_NWS = EGAROUCID_MID_ETC_DEPTH_NWS;

inline bool transposition_cutoff(Search *search, const uint32_t hash_code, int depth, int *alpha, int *beta, int *v, uint_fast8_t moves[]) {
    int lower = -SEARCH_SCORE_MAX, upper = SEARCH_SCORE_MAX;
    transposition_table.get(search, hash_code, depth, &lower, &upper, moves);
    if (upper == lower || upper <= *alpha) {
        *v = upper;
        return true;
    }
    if (*beta <= lower) {
        *v = lower;
        return true;
    }
    if (*alpha < lower) {
        *alpha = lower;
    }
    if(upper < *beta) {
        *beta = upper;
    }
    return false;
}

inline bool transposition_cutoff_bestmove(Search *search, const uint32_t hash_code, int depth, int *alpha, int *beta, int *v, int *best_move) {
    int lower = -SEARCH_SCORE_MAX, upper = SEARCH_SCORE_MAX;
    uint_fast8_t moves[N_TRANSPOSITION_MOVES];
    transposition_table.get(search, hash_code, depth, &lower, &upper, moves);
    if (upper == lower || upper <= *alpha) {
        *v = upper;
        *best_move = moves[0];
        return true;
    }
    if (*beta <= lower) {
        *v = lower;
        *best_move = moves[0];
        return true;
    }
    if (*alpha < lower) {
        *alpha = lower;
    }
    if(upper < *beta) {
        *beta = upper;
    }
    return false;
}

inline bool transposition_cutoff_nws(Search *search, const uint32_t hash_code, int depth, int alpha, int *v, uint_fast8_t moves[]) {
    int lower = -SEARCH_SCORE_MAX, upper = SEARCH_SCORE_MAX;
    transposition_table.get(search, hash_code, depth, &lower, &upper, moves);
    if (upper == lower || upper <= alpha) {
        *v = upper;
        return true;
    }
    if (alpha < lower) {
        *v = lower;
        return true;
    }
    return false;
}

inline bool transposition_cutoff_nws(Search *search, const uint32_t hash_code, int depth, int alpha, int *v) {
    int lower = -SEARCH_SCORE_MAX, upper = SEARCH_SCORE_MAX;
    transposition_table.get_bounds(search, hash_code, depth, &lower, &upper);
    if (upper == lower || upper <= alpha) {
        *v = upper;
        return true;
    }
    if (alpha < lower) {
        *v = lower;
        return true;
    }
    return false;
}

inline bool transposition_cutoff_nws_bestmove(Search *search, const uint32_t hash_code, int depth, int alpha, int *v, int *best_move) {
    int lower = -SEARCH_SCORE_MAX, upper = SEARCH_SCORE_MAX;
    uint_fast8_t moves[N_TRANSPOSITION_MOVES];
    transposition_table.get(search, hash_code, depth, &lower, &upper, moves);
    if (upper == lower || upper <= alpha) {
        *v = upper;
        *best_move = moves[0];
        return true;
    }
    if (alpha < lower) {
        *v = lower;
        *best_move = moves[0];
        return true;
    }
    return false;
}



/*
    @brief Enhanced Transposition Cutoff (ETC)

    @param hash_level_failed    hash level used when failed
    @param hash_level           new hash level
    @return hash resized?
*/
inline bool etc(Search *search, std::vector<Flip_value> &move_list, int depth, int *alpha, int *beta, int *v, int *n_etc_done) {
    *n_etc_done = 0;
    int l, u;
    for (Flip_value &flip_value: move_list) {
        l = -SEARCH_SCORE_MAX;
        u = SEARCH_SCORE_MAX;
        search->move_noeval(&flip_value.flip);
            if (transposition_table.has_node_any_level_get_bounds(search, search->board.hash(), depth - 1, &l, &u)) {
                flip_value.value = W_TT_BONUS;
            }
        search->undo_noeval(&flip_value.flip);
        if (*beta <= -u) { // alpha < beta <= -u <= -l
            *v = -u;
            return true; // fail high
        } else if (*alpha <= -u && -u < *beta) { // alpha <= -u <= beta <= -l or alpha <= -u <= -l <= beta
            *alpha = -u; // update alpha (alpha <= -u)
            *v = -u;
            if (-l <= *v || u == l) { // better move already found or this move is already done
                flip_value.flip.flip = 0ULL; // make this move invalid
                flip_value.value = -INF;
                ++(*n_etc_done);
            }
        } else if (-l <= *alpha) { // -u <= -l <= alpha < beta
            *v = std::max(*v, -l); // this move is worse than alpha
            flip_value.flip.flip = 0ULL; // make this move invalid
            flip_value.value = -INF;
            ++(*n_etc_done);
        }
    }
    return false;
}

/*
    @brief Enhanced Transposition Cutoff (ETC)

    @param hash_level_failed    hash level used when failed
    @param hash_level           new hash level
    @return hash resized?
*/
inline bool etc(Search *search, Flip_value move_list[], int canput, int depth, int *alpha, int *beta, int *v, int *n_etc_done) {
    *n_etc_done = 0;
    int l, u;
    for (int i = 0; i < canput; ++i) {
        l = -SEARCH_SCORE_MAX;
        u = SEARCH_SCORE_MAX;
        search->move_noeval(&move_list[i].flip);
            if (transposition_table.has_node_any_level_get_bounds(search, search->board.hash(), depth - 1, &l, &u)) {
                move_list[i].value = W_TT_BONUS;
            }
        search->undo_noeval(&move_list[i].flip);
        if (*beta <= -u) { // alpha < beta <= -u <= -l
            *v = -u;
            return true; // fail high
        } else if (*alpha <= -u && -u < *beta) { // alpha <= -u <= beta <= -l or alpha <= -u <= -l <= beta
            *alpha = -u; // update alpha (alpha <= -u)
            *v = -u;
            if (-l <= *v || u == l) { // better move already found or this move is already done
                move_list[i].flip.flip = 0ULL; // make this move invalid
                move_list[i].value = -INF;
                ++(*n_etc_done);
            }
        } else if (-l <= *alpha) { // -u <= -l <= alpha < beta
            *v = std::max(*v, -l); // this move is worse than alpha
            move_list[i].flip.flip = 0ULL; // make this move invalid
            move_list[i].value = -INF;
            ++(*n_etc_done);
        }
    }
    return false;
}

#if EGAROUCID_END_ESC
#include "stability.hpp"
#include <array>

inline constexpr auto esc_rays = [] {
    std::array<Esc_lines, HW2> rays{};
    for (int x = 0; x < HW2; ++x) {
        for (int y = 0; y < HW2; ++y) {
            const uint64_t bit = 1ULL << y;
            if (x / HW == y / HW) rays[x].h |= bit;
            if (x % HW == y % HW) rays[x].v |= bit;
            if (x / HW + x % HW == y / HW + y % HW) rays[x].d7 |= bit;
            if (x / HW - x % HW == y / HW - y % HW) rays[x].d9 |= bit;
        }
    }
    return rays;
}();

inline Esc_lines esc_child_lines(const Esc_lines &base, uint64_t occupied, int pos) {
    // Only the square just played changes occupancy. Compare entire lines
    // in parallel, retaining full lines which do not cross that square.
    const Esc_lines &ray = esc_rays[pos];
#if USE_SIMD
    const __m256i mask = _mm256_load_si256(reinterpret_cast<const __m256i *>(&ray));
    const __m256i prior = _mm256_load_si256(reinterpret_cast<const __m256i *>(&base));
    const __m256i hit = _mm256_cmpeq_epi64(_mm256_and_si256(mask, _mm256_set1_epi64x(occupied)), mask);
    Esc_lines child;
    _mm256_store_si256(reinterpret_cast<__m256i *>(&child), _mm256_or_si256(prior, _mm256_and_si256(hit, mask)));
    return child;
#else
    const auto complete = [occupied](uint64_t mask) { return (mask & ~occupied) ? 0ULL : mask; };
    return {base.h | complete(ray.h), base.v | complete(ray.v),
            base.d7 | complete(ray.d7), base.d9 | complete(ray.d9)};
#endif
}

inline bool esc_enabled(const Search *search, int alpha) {
    return score_floor_div(-alpha - 1) >= stability_threshold_nws[search->n_discs + 1];
}

// Return the parent's lower bound exactly when ordinary child NWS SC cuts.
// The child's opponent is the player who just moved.
inline int esc_probe(const Board &child, const Esc_lines &base, int pos, int alpha) {
    if (search_score_from_disc(2 * pop_count_ull(child.opponent) - HW2) <= alpha)
        return SEARCH_SCORE_UNDEFINED;
    const auto lines = esc_child_lines(base, child.player | child.opponent, pos);
    const int lower = search_score_from_disc(2 * pop_count_ull(calc_stability(child.opponent, child.player, &lines)) - HW2);
    return lower > alpha ? lower : SEARCH_SCORE_UNDEFINED;
}

#if EGAROUCID_END_ESC_V2
// Heuristics affect whether a probe runs, never its proof. Leave child SC
// intact on all untested moves. Edge placements can change the edge seeds;
// interior placements cannot flip an edge disc.
inline bool esc_v2_window(const Search *search, int alpha) {
    const int e = HW2 - search->n_discs;
    return e >= 14 && e <= 20 && search->mpc_level == MPC_100_LEVEL &&
           alpha < -search_score_from_disc(30) && esc_enabled(search, alpha);
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
inline bool esc_remaining(Search *search, Flip_value moves[], int count, int alpha, int *v) {
    Esc_lines base;
    bool ready = false;
    for (int i = 0; i < count; ++i) {
        const Flip &move = moves[i].flip;
        if (!move.flip || !((1ULL << move.pos) & 0xFF818181818181FFULL)) continue;
        if (!ready) {
            full_stability(search->board.player | search->board.opponent, &base.h, &base.v, &base.d7, &base.d9);
            ready = true;
        }
        const Board child = search->board.move_copy(&move);
        const int bound = esc_probe(child, base, move.pos, alpha);
        if (bound != SEARCH_SCORE_UNDEFINED) {
            *v = bound;
            return true;
        }
#if EGAROUCID_ESC_SKIP
        moves[i].static_eval = Nws_node_hint::sc_checked;
#endif
    }
    return false;
}
#endif
#endif

// Enhanced Transposition Cutoff (ETC) for NWS. Both overloads use the same probe order.
inline bool etc_nws(Search *search, Flip_value move_list[], int canput, int depth, int alpha, int *v, int *n_etc_done
#if EGAROUCID_END_ESC
    , bool is_end_search = false
#endif
) {
#if EGAROUCID_END_ESC && !EGAROUCID_END_ESC_V2
    const bool esc = is_end_search && esc_enabled(search, alpha);
    Esc_lines base;
    if (esc) full_stability(search->board.player | search->board.opponent, &base.h, &base.v, &base.d7, &base.d9);
#endif
    *n_etc_done = 0;
    int l, u;
#if EGAROUCID_ETC_CHILD_PREFETCH && USE_CLUSTERED_TT && USE_SIMD
    uint32_t hashes[MAX_N_BRANCHES];
    const bool prefetch = depth >= 8 && canput >= 4 && canput <= MAX_N_BRANCHES;
    if (prefetch) {
        for (int i = 0; i < canput; ++i) {
            hashes[i] = search->board.move_copy(&move_list[i].flip).hash();
            transposition_table.prefetch_child(hashes[i]);
        }
    }
#endif
    for (int i = 0; i < canput; ++i) {
        l = -SEARCH_SCORE_MAX;
        u = SEARCH_SCORE_MAX;
        search->move_noeval(&move_list[i].flip);
#if EGAROUCID_ETC_CHILD_PREFETCH && USE_CLUSTERED_TT && USE_SIMD
        const uint32_t hash = prefetch ? hashes[i] : search->board.hash();
#else
        const uint32_t hash = search->board.hash();
#endif
#if EGAROUCID_END_ESC && !EGAROUCID_END_ESC_V2
        if (esc) {
            const int bound = esc_probe(search->board, base, move_list[i].flip.pos, alpha);
            if (bound != SEARCH_SCORE_UNDEFINED) {
                search->undo_noeval(&move_list[i].flip);
                *v = bound;
                return true;
            }
#if EGAROUCID_ESC_SKIP
            move_list[i].static_eval = Nws_node_hint::sc_checked;
#endif
        }
#endif
        if (transposition_table.has_node_any_level_get_bounds(search, hash, depth - 1, &l, &u)) {
            move_list[i].value = W_NWS_TT_BONUS;
        }
        search->undo_noeval(&move_list[i].flip);
        if (alpha < -u) { // fail high at parent node
            *v = -u;
            return true;
        }
        if (-alpha <= l) { // fail high at child node
            if (*v < -l)
                *v = -l;
            move_list[i].flip.flip = 0ULL; // make this move invalid
            move_list[i].value = -INF;
            ++(*n_etc_done);
        }
    }
#if EGAROUCID_END_ESC && EGAROUCID_END_ESC_V2
    if (is_end_search && esc_v2_window(search, alpha))
        return esc_remaining(search, move_list, canput, alpha, v);
#endif
    return false;
}

inline bool etc_nws(Search *search, std::vector<Flip_value> &move_list, int depth, int alpha, int *v, int *n_etc_done) {
    return etc_nws(search, move_list.data(), static_cast<int>(move_list.size()), depth, alpha, v, n_etc_done);
}
