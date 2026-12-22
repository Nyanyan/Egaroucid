/*
    Egaroucid Project

    @file endsearch_nws.hpp
        Search near endgame with NWS (Null Window Search)
        last2/3/4_nws imported from Edax AVX, (C) 1998 - 2018 Richard Delorme, 2014 - 23 Toshihiko Okuhara
    @date 2021-2026
    @author Takuto Yamana
    @author Toshihiko Okuhara
    @license GPL-3.0-or-later
*/

#pragma once
#include <atomic>
#include <iostream>
#include <vector>
#include <functional>
#include "setting.hpp"
#include "common.hpp"
#include "board.hpp"
#include "evaluate.hpp"
#include "search.hpp"
#include "move_ordering.hpp"
#include "mo_stats.hpp"
#include "multi_probcut.hpp"
#include "transposition_table.hpp"
#include "util.hpp"
#include "stability_cutoff.hpp"
#include "endsearch_common.hpp"
#include "parallel.hpp"
#include "ybwc.hpp"
#if USE_SIMD
#include "endsearch_nws_last_simd.hpp"
#else
#include "endsearch_nws_last_generic.hpp"
#endif

constexpr int LOCAL_TT_SIZE = 2048;
constexpr int LOCAL_TT_SIZE_BIT = 11;
static_assert(
    (END_NWS_CANCELLATION_POLL_MASK & (END_NWS_CANCELLATION_POLL_MASK + 1)) == 0,
    "END_NWS_CANCELLATION_POLL_MASK must be one less than a power of two"
);

inline bool end_nws_cancellation_requested(Search *search, const Search_cancellation_context &cancellation) {
#if USE_END_NWS_CANCELLATION_POLLING
    return
        (search->n_nodes & END_NWS_CANCELLATION_POLL_MASK) == 0ULL &&
        !is_searching(cancellation);
#else
    (void)search;
    (void)cancellation;
    return false;
#endif
}

/*
    @brief Get a final score with few empties (NWS)

    Only with parity-based ordering.
    imported from search_shallow of Edax AVX, (C) 1998 - 2018 Richard Delorme, 2014 - 23 Toshihiko Okuhara

    @param search               search information
    @param alpha                alpha value (beta value is alpha + 1)
    @param skipped              already passed?
    @param cancellation         linked flags for terminating this search
    @return the final score
*/
#if EGAROUCID_W7_END6_REUSE_NOINLINE
// Only the entry from simple carries a mask. Passes and deeper calls use
// the ordinary specialization, with no check for a reusable mask.
template<bool KnownSix = false>
EGAROUCID_NOINLINE int nega_alpha_end_fast_nws(Search *search, int alpha, const bool skipped,
        const Search_cancellation_context &cancellation, uint64_t legal = LEGAL_UNDEFINED) {
#else
int nega_alpha_end_fast_nws(Search *search, int alpha, const bool skipped, const Search_cancellation_context &cancellation) {
#endif
    if (end_nws_cancellation_requested(search, cancellation)) {
        return SCORE_UNDEFINED;
    }
    EGAROUCID_COUNT_SEARCH_NODE(search);
    ALL_SPLIT_COUNT_NWS_VISIT();
#if USE_SEARCH_STATISTICS
    ++search->n_nodes_discs[search->n_discs];
#endif
#if USE_END_SC
    if (!skipped) {
        int stab_res = stability_cut_nws(search, alpha);
        if (stab_res != SCORE_UNDEFINED) {
            return stab_res;
        }
    }
#endif
#if EGAROUCID_W7_END6_REUSE_NOINLINE
    if constexpr (!KnownSix) legal = search->board.get_legal();
#else
    uint64_t legal = search->board.get_legal();
#endif
    if (legal == 0ULL) {
        if (skipped) {
            return end_evaluate(&search->board);
        }
        search->pass_noeval();
            const int child_value = nega_alpha_end_fast_nws(search, -alpha - 1, true, cancellation);
        search->pass_noeval();
        return child_value == SCORE_UNDEFINED ? SCORE_UNDEFINED : -child_value;
    }

    Board board0;
    search->board.copy(&board0);
    int v = -SCORE_INF;
    int g;
    Flip flip;
    uint_fast8_t cell;
    uint64_t prioritymoves = legal;
#if USE_END_PO
    prioritymoves &= empty1_bb(search->board.player, search->board.opponent);
    if (prioritymoves == 0) {
        prioritymoves = legal;
    }
#endif
    
#if EGAROUCID_W7_END6_REUSE_NOINLINE
    if (!KnownSix && search->n_discs == 59) {
#else
    if (search->n_discs == 59) {     // transfer to lastN, no longer uses n_discs, parity
#endif
        do {
            legal ^= prioritymoves;
            for (cell = first_bit(&prioritymoves); prioritymoves; cell = next_bit(&prioritymoves)) {
                calc_flip(&flip, &board0, cell);
                board0.move_copy(&flip, &search->board);
                g = last4_nws(search, alpha);
                if (alpha < g) {
                    board0.copy(&search->board);
                    return g;
                }
                if (v < g) {
                    v = g;
                }
            }
        } while ((prioritymoves = legal));
    } else {
        ++search->n_discs;  // for next depth
        do {
            legal ^= prioritymoves;
            for (cell = first_bit(&prioritymoves); prioritymoves; cell = next_bit(&prioritymoves)) {
                calc_flip(&flip, &board0, cell);
                board0.move_copy(&flip, &search->board);
                const int child_value = nega_alpha_end_fast_nws(search, -alpha - 1, false, cancellation);
                if (child_value == SCORE_UNDEFINED) {
                    --search->n_discs;
                    board0.copy(&search->board);
                    return SCORE_UNDEFINED;
                }
                g = -child_value;
                if (alpha < g) {
                    --search->n_discs;
                    board0.copy(&search->board);
                    return g;
                }
                if (v < g) {
                    v = g;
                }
            }
        } while ((prioritymoves = legal));
        --search->n_discs;
    }
    board0.copy(&search->board);
    return v;
}

struct LocalTTEntry {
    uint64_t player;
    uint64_t opponent;
    int lower;
    int upper;
#if USE_LOCAL_TT_STATISTICS && DOGAI_LOCAL_TT_EMPTIES_MASK
    uint64_t writer_player; // real board of the last writer, statistics only
#endif

    bool cmp(Board *board) {
        return board->player == player && board->opponent == opponent;
    }

    void set_score(Board *board, int l, int u) {
        player = board->player;
        opponent = board->opponent;
        lower = l;
        upper = u;
    }

};

static thread_local LocalTTEntry lttable[MID_TO_END_DEPTH - END_FAST_DEPTH][LOCAL_TT_SIZE];

#if DOGAI_LOCAL_TT_EMPTIES_MASK
static_assert((DOGAI_LOCAL_TT_EMPTIES_MASK & ~0x1FC0) == 0, "local table holds children with 6 to 12 empties");

// The four lines through each square: horizontal, vertical, d7 and d9.
struct Dogai_lines {
    uint64_t line[HW2][4];
};

constexpr Dogai_lines make_dogai_lines() {
    Dogai_lines res{};
    for (int cell = 0; cell < HW2; ++cell) {
        for (int sq = 0; sq < HW2; ++sq) {
            const int dy = sq / HW - cell / HW, dx = sq % HW - cell % HW;
            const uint64_t bit = 1ULL << sq;
            if (dy == 0) res.line[cell][0] |= bit;
            if (dx == 0) res.line[cell][1] |= bit;
            if (dy == -dx) res.line[cell][2] |= bit;
            if (dy == dx) res.line[cell][3] |= bit;
        }
    }
    return res;
}

inline constexpr Dogai_lines dogai_lines = make_dogai_lines();

// Full lines of a parent whose children reach the local table.
struct Dogai_full_lines {
    uint64_t h = 0, v = 0, d7 = 0, d9 = 0;
    bool enabled = false;
};

inline Dogai_full_lines dogai_local_tt_full_lines(const Board &board, const uint32_t child_n_discs) {
    Dogai_full_lines res;
    if ((DOGAI_LOCAL_TT_EMPTIES_MASK >> (HW2 - child_n_discs)) & 1) {
        res.enabled = true;
        full_stability(board.player | board.opponent, &res.h, &res.v, &res.d7, &res.d9);
    }
    return res;
}

/*
    @brief Solid discs of the side to move in a child that reaches the local table

    A solid disc has all four lines full, so it never flips and never takes
    part in a flip. The child is stored with these discs given to the
    opponent, and its score is 2 * (number of them) higher than that of the
    stored board. Only the lines through the new disc can become full.
*/
inline uint64_t dogai_local_tt_child_solid(const Dogai_full_lines &parent, const Board &child, const uint_fast8_t cell) {
    if (!parent.enabled) {
        return 0;
    }
    const uint64_t empty = ~(child.player | child.opponent);
    const uint64_t *line = dogai_lines.line[cell];
    const uint64_t h = parent.h | ((line[0] & empty) ? 0 : line[0]);
    const uint64_t v = parent.v | ((line[1] & empty) ? 0 : line[1]);
    const uint64_t d7 = parent.d7 | ((line[2] & empty) ? 0 : line[2]);
    const uint64_t d9 = parent.d9 | ((line[3] & empty) ? 0 : line[3]);
    return h & v & d7 & d9 & child.player;
}

// Child bounds are stored from the parent's view: parent's value + ofs.
inline int dogai_local_tt_bound(const int stored, const int ofs) {
    return std::clamp(stored - ofs, -SCORE_MAX, SCORE_MAX);
}
#endif

#if USE_LOCAL_TT_STATISTICS
struct LocalTTStats {
    std::atomic<uint64_t> probes{0};
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> lower_cuts{0};
    std::atomic<uint64_t> upper_cuts{0};
    std::atomic<uint64_t> lower_stores{0};
    std::atomic<uint64_t> upper_stores{0};
    std::atomic<uint64_t> overwrites{0};
    std::atomic<uint64_t> occupied_misses{0};
    std::atomic<uint64_t> solid_probes{0};       // probes whose child has solid discs of the side to move
    std::atomic<uint64_t> other_board_hits{0};   // hits written by a board differing in solid-disc colors
    std::atomic<uint64_t> other_board_cuts{0};   // cutoffs from those hits
};

inline LocalTTStats local_tt_stats[MID_TO_END_DEPTH - END_FAST_DEPTH];

inline uint32_t local_tt_depth_index(uint32_t n_discs) {
    return HW2 - n_discs - END_FAST_DEPTH;
}

inline bool local_tt_is_occupied(const LocalTTEntry *tt) {
    return tt->player != 0ULL || tt->opponent != 0ULL || tt->lower != 0 || tt->upper != 0;
}

inline void local_tt_record_probe(uint32_t n_discs, LocalTTEntry *tt, Board *board) {
    const uint32_t idx = local_tt_depth_index(n_discs);
    local_tt_stats[idx].probes.fetch_add(1, std::memory_order_relaxed);
    if (local_tt_is_occupied(tt) && !tt->cmp(board)) {
        local_tt_stats[idx].occupied_misses.fetch_add(1, std::memory_order_relaxed);
    }
}

inline void local_tt_record_hit(uint32_t n_discs) {
    local_tt_stats[local_tt_depth_index(n_discs)].hits.fetch_add(1, std::memory_order_relaxed);
}

inline void local_tt_record_lower_cut(uint32_t n_discs) {
    local_tt_stats[local_tt_depth_index(n_discs)].lower_cuts.fetch_add(1, std::memory_order_relaxed);
}

inline void local_tt_record_upper_cut(uint32_t n_discs) {
    local_tt_stats[local_tt_depth_index(n_discs)].upper_cuts.fetch_add(1, std::memory_order_relaxed);
}

inline void local_tt_record_store(uint32_t n_discs, LocalTTEntry *tt, Board *board, const bool lower_store) {
    const uint32_t idx = local_tt_depth_index(n_discs);
    if (lower_store) {
        local_tt_stats[idx].lower_stores.fetch_add(1, std::memory_order_relaxed);
    } else {
        local_tt_stats[idx].upper_stores.fetch_add(1, std::memory_order_relaxed);
    }
    if (local_tt_is_occupied(tt) && !tt->cmp(board)) {
        local_tt_stats[idx].overwrites.fetch_add(1, std::memory_order_relaxed);
    }
}

#if DOGAI_LOCAL_TT_EMPTIES_MASK
inline void local_tt_record_solid_probe(uint32_t n_discs, uint64_t solid) {
    if (solid) {
        local_tt_stats[local_tt_depth_index(n_discs)].solid_probes.fetch_add(1, std::memory_order_relaxed);
    }
}

inline bool local_tt_record_other_board_hit(uint32_t n_discs, const LocalTTEntry *tt, uint64_t real_player) {
    const bool other = tt->writer_player != real_player;
    if (other) {
        local_tt_stats[local_tt_depth_index(n_discs)].other_board_hits.fetch_add(1, std::memory_order_relaxed);
    }
    return other;
}

inline void local_tt_record_other_board_cut(uint32_t n_discs, bool other) {
    if (other) {
        local_tt_stats[local_tt_depth_index(n_discs)].other_board_cuts.fetch_add(1, std::memory_order_relaxed);
    }
}
#endif

inline void local_tt_stats_print() {
    uint64_t total_probes = 0;
    uint64_t total_hits = 0;
    uint64_t total_lower_cuts = 0;
    uint64_t total_upper_cuts = 0;
    uint64_t total_lower_stores = 0;
    uint64_t total_upper_stores = 0;
    uint64_t total_overwrites = 0;
    uint64_t total_occupied_misses = 0;
    std::cout << "LOCAL_TT_STATS_BEGIN\n";
    std::cout << "empties\tprobes\thits\tlower_cuts\tupper_cuts\tlower_stores\tupper_stores\toverwrites\toccupied_misses\tsolid_probes\tother_board_hits\tother_board_cuts\n";
    for (int i = 0; i < MID_TO_END_DEPTH - END_FAST_DEPTH; ++i) {
        const uint64_t probes = local_tt_stats[i].probes.load(std::memory_order_relaxed);
        const uint64_t hits = local_tt_stats[i].hits.load(std::memory_order_relaxed);
        const uint64_t lower_cuts = local_tt_stats[i].lower_cuts.load(std::memory_order_relaxed);
        const uint64_t upper_cuts = local_tt_stats[i].upper_cuts.load(std::memory_order_relaxed);
        const uint64_t lower_stores = local_tt_stats[i].lower_stores.load(std::memory_order_relaxed);
        const uint64_t upper_stores = local_tt_stats[i].upper_stores.load(std::memory_order_relaxed);
        const uint64_t overwrites = local_tt_stats[i].overwrites.load(std::memory_order_relaxed);
        const uint64_t occupied_misses = local_tt_stats[i].occupied_misses.load(std::memory_order_relaxed);
        if (probes || lower_stores || upper_stores) {
            std::cout << (i + END_FAST_DEPTH) << '\t'
                << probes << '\t'
                << hits << '\t'
                << lower_cuts << '\t'
                << upper_cuts << '\t'
                << lower_stores << '\t'
                << upper_stores << '\t'
                << overwrites << '\t'
                << occupied_misses << '\t'
                << local_tt_stats[i].solid_probes.load(std::memory_order_relaxed) << '\t'
                << local_tt_stats[i].other_board_hits.load(std::memory_order_relaxed) << '\t'
                << local_tt_stats[i].other_board_cuts.load(std::memory_order_relaxed) << '\n';
        }
        total_probes += probes;
        total_hits += hits;
        total_lower_cuts += lower_cuts;
        total_upper_cuts += upper_cuts;
        total_lower_stores += lower_stores;
        total_upper_stores += upper_stores;
        total_overwrites += overwrites;
        total_occupied_misses += occupied_misses;
    }
    std::cout << "total\t"
        << total_probes << '\t'
        << total_hits << '\t'
        << total_lower_cuts << '\t'
        << total_upper_cuts << '\t'
        << total_lower_stores << '\t'
        << total_upper_stores << '\t'
        << total_overwrites << '\t'
        << total_occupied_misses << '\n';
    std::cout << "LOCAL_TT_STATS_END\n";
}
#endif

inline uint32_t hash_bb(Board *board) {
#if USE_SIMD && USE_CRC32C_HASH_LTT
    uint64_t res = _mm_crc32_u64(0, board->player);
    res = _mm_crc32_u64(res, board->opponent);
    return res & (LOCAL_TT_SIZE - 1);
#else
    return ((board->player * 0x9dda1c54cfe6b6e9ull) ^ (board->opponent * 0xa2e6c0300831e05aull)) >> (HW2 - LOCAL_TT_SIZE_BIT);
#endif
}

inline LocalTTEntry *get_ltt(Board *board, uint32_t n_discs) {
    return lttable[HW2 - n_discs - END_FAST_DEPTH] + hash_bb(board);
}

#if EGAROUCID_ESC_SKIP
// One byte replaces the pass flag. Recursive calls from the end solver
// construct a fresh state from bool, consuming the ESC tag in one ply.
class End_nws_entry {
    enum State : uint8_t { normal, pass, checked } state;
public:
    constexpr End_nws_entry(bool passed) : state(passed ? pass : normal) {}
    explicit constexpr End_nws_entry(Nws_node_hint h)
        : state(h.is_after_pass() ? pass : h.esc_done() ? checked : normal) {}
    constexpr operator bool() const { return state == pass; }
    friend constexpr bool end_nws_needs_sc(End_nws_entry e) { return e.state == normal; }
};
#else
using End_nws_entry = bool;
inline constexpr bool end_nws_needs_sc(bool passed) { return !passed; }
#endif

/*
    @brief Get a final score with some empties (NWS)

    Search with move ordering for endgame and transposition tables.

    @param search               search information
    @param alpha                alpha value (beta value is alpha + 1)
    @param skipped              already passed?
    @param legal                for use of previously calculated legal bitboard
    @param cancellation         linked flags for terminating this search
    @return the final score
*/
int nega_alpha_end_simple_nws(Search *search, int alpha, const End_nws_entry skipped, uint64_t legal, const Search_cancellation_context &cancellation) {
    if (end_nws_cancellation_requested(search, cancellation)) {
        return SCORE_UNDEFINED;
    }
    if (search->n_discs >= HW2 - END_FAST_DEPTH) {
#if EGAROUCID_W7_END6_REUSE_NOINLINE
        if (search->n_discs == HW2 - 6 && !skipped && legal != LEGAL_UNDEFINED) {
            return nega_alpha_end_fast_nws<true>(search, alpha, skipped, cancellation, legal);
        }
#endif
        return nega_alpha_end_fast_nws(search, alpha, skipped, cancellation);
    }
    MO_STATS_END_FRAME(search, HW2 - search->n_discs, alpha + 1);
    EGAROUCID_COUNT_SEARCH_NODE(search);
    ALL_SPLIT_COUNT_NWS_VISIT();
#if USE_SEARCH_STATISTICS
    ++search->n_nodes_discs[search->n_discs];
#endif
#if USE_END_SC
    if (end_nws_needs_sc(skipped)) {
        int stab_res = stability_cut_nws(search, alpha);
        if (stab_res != SCORE_UNDEFINED) {
            return MO_STATS_RESULT(stab_res);
        }
    }
#endif
    if (legal == LEGAL_UNDEFINED) {
        legal = search->board.get_legal();
    }
    int v = -SCORE_INF;
    if (legal == 0ULL) {
        if (skipped) {
            return MO_STATS_RESULT(end_evaluate(&search->board));
        }
        search->pass_noeval();
            MO_STATS_BEFORE();
            const int child_value = nega_alpha_end_simple_nws(search, -alpha - 1, true, LEGAL_UNDEFINED, cancellation);
        search->pass_noeval();
        return MO_STATS_RESULT(child_value == SCORE_UNDEFINED ? SCORE_UNDEFINED : -child_value);
    }
    const int canput = pop_count_ull(legal);
    const uint32_t child_n_discs = search->n_discs + 1;
    LocalTTEntry *const child_lttable =
        lttable[HW2 - child_n_discs - END_FAST_DEPTH];
    Flip_value move_list[END_SIMPLE_DEPTH];
#if DOGAI_LOCAL_TT_EMPTIES_MASK
    uint64_t solids[END_SIMPLE_DEPTH];
#endif
    int idx = 0;
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        calc_flip_value(&move_list[idx], &search->board, cell);
        if (move_list[idx].flip.flip == search->board.opponent) {
            return MO_STATS_RESULT(SCORE_MAX);
        }
        ++idx;
    }
    int g;
    // move ordering
#if DOGAI_LOCAL_TT_EMPTIES_MASK
    const Dogai_full_lines parent_full = dogai_local_tt_full_lines(search->board, child_n_discs);
#endif
#ifdef EGAROUCID_MO_STATS
    const uint_fast8_t mo_no_tt[] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
    MO_STATS_PREPARE(move_list, canput, mo_no_tt);
#endif
    uint64_t done = 0;
    if (canput > 1) {
        for (int i = 0; i < canput; ++i) {
            Flip_value *flip_value = move_list + i;
            flip_value->value = 0;
            if (search->parity & cell_div4[flip_value->flip.pos]) {
                flip_value->value += W_END_NWS_SIMPLE_PARITY;
            }
            search->move_noeval(&flip_value->flip);
                Board nboard = search->board;
                // static_eval is unused in endgame move ordering.  Carry the
                // already-computed local-TT index with the move through sort.
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                const uint64_t solid = dogai_local_tt_child_solid(parent_full, nboard, flip_value->flip.pos);
                const int ofs = 2 * pop_count_ull(solid);
                solids[i] = solid;
                nboard.player ^= solid;
                nboard.opponent ^= solid;
                // The move's index rides above the table index.
                flip_value->static_eval = hash_bb(&nboard) | (i << LOCAL_TT_SIZE_BIT);
                LocalTTEntry *tt = child_lttable + (flip_value->static_eval & (LOCAL_TT_SIZE - 1));
#else
                constexpr int ofs = 0;
                flip_value->static_eval = hash_bb(&nboard);
                LocalTTEntry *tt = child_lttable + flip_value->static_eval;
#endif
#if USE_LOCAL_TT_STATISTICS
                local_tt_record_probe(child_n_discs, tt, &nboard);
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                local_tt_record_solid_probe(child_n_discs, solid);
#endif
#endif
                if (tt->cmp(&nboard)) {
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                    const int tt_lower = dogai_local_tt_bound(tt->lower, ofs);
                    const int tt_upper = dogai_local_tt_bound(tt->upper, ofs);
#else
                    const int tt_lower = tt->lower;
                    const int tt_upper = tt->upper;
#endif
#if USE_LOCAL_TT_STATISTICS
                    local_tt_record_hit(child_n_discs);
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                    const bool other_board = local_tt_record_other_board_hit(child_n_discs, tt, search->board.player);
#endif
#endif
                    if (alpha < tt_lower) {
#if USE_LOCAL_TT_STATISTICS
                        local_tt_record_lower_cut(child_n_discs);
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                        local_tt_record_other_board_cut(child_n_discs, other_board);
#endif
#endif
                        v = tt_lower;
                        search->undo_noeval(&flip_value->flip);
                        return MO_STATS_RESULT(v);
                    }
                    if (tt_upper <= alpha) {
#if USE_LOCAL_TT_STATISTICS
                        local_tt_record_upper_cut(child_n_discs);
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                        local_tt_record_other_board_cut(child_n_discs, other_board);
#endif
#endif
                        if (v < tt_upper) {
                            v = tt_upper;
                        }
                        done |= (1ULL << flip_value->flip.pos);
                        search->undo_noeval(&flip_value->flip);
                        continue;
                    }
                }
                flip_value->n_legal = search->board.get_legal();
                int nm = get_n_moves_cornerX2(flip_value->n_legal);
                if (nm <= 1) {
                    MO_STATS_BEFORE();
                    const int child_value = nega_alpha_end_simple_nws(search, -alpha - 1, false, flip_value->n_legal, cancellation);
                    search->undo_noeval(&flip_value->flip);
                    if (child_value == SCORE_UNDEFINED) {
                        return MO_STATS_RESULT(SCORE_UNDEFINED);
                    }
                    g = -child_value;
                    MO_STATS_AFTER(flip_value->flip.pos, g);
                    if (v < g) {
                        v = g;
                        if (alpha < v) {
#if USE_LOCAL_TT_STATISTICS
                            local_tt_record_store(child_n_discs, tt, &nboard, true);
#endif
                            tt->set_score(&nboard, v + ofs, 64);
#if USE_LOCAL_TT_STATISTICS && DOGAI_LOCAL_TT_EMPTIES_MASK
                            tt->writer_player = nboard.player ^ solid;
#endif
                            return MO_STATS_RESULT(v);
                        }
                    }
#if USE_LOCAL_TT_STATISTICS
                    local_tt_record_store(child_n_discs, tt, &nboard, false);
#endif
                    tt->set_score(&nboard, -64, g + ofs);
#if USE_LOCAL_TT_STATISTICS && DOGAI_LOCAL_TT_EMPTIES_MASK
                    tt->writer_player = nboard.player ^ solid;
#endif
                    done |= (1ULL << flip_value->flip.pos);
                    continue;
                }
                flip_value->value += (MO_OFFSET_L_PM - nm) * W_END_NWS_SIMPLE_MOBILITY;
            search->undo_noeval(&flip_value->flip);
        }
    }

    for (int move_idx = 0; move_idx < canput; ++move_idx) {
        swap_next_best_move(move_list, move_idx, canput);
        if ((1ULL << move_list[move_idx].flip.pos) & done) {
            continue;
        }
        search->move_noeval(&move_list[move_idx].flip);
            Board nboard = search->board;
#if DOGAI_LOCAL_TT_EMPTIES_MASK
            const uint64_t solid = canput > 1
                ? solids[move_list[move_idx].static_eval >> LOCAL_TT_SIZE_BIT]
                : dogai_local_tt_child_solid(parent_full, nboard, move_list[move_idx].flip.pos);
            const int ofs = 2 * pop_count_ull(solid);
            nboard.player ^= solid;
            nboard.opponent ^= solid;
            const uint32_t ltt_index = canput > 1
                ? move_list[move_idx].static_eval & (LOCAL_TT_SIZE - 1)
                : hash_bb(&nboard);
#else
            constexpr int ofs = 0;
            const uint32_t ltt_index = canput > 1
                ? move_list[move_idx].static_eval
                : hash_bb(&nboard);
#endif
            LocalTTEntry *tt = child_lttable + ltt_index;
            MO_STATS_BEFORE();
            const int child_value = nega_alpha_end_simple_nws(search, -alpha - 1, false, move_list[move_idx].n_legal, cancellation);
        search->undo_noeval(&move_list[move_idx].flip);
        if (child_value == SCORE_UNDEFINED) {
            return MO_STATS_RESULT(SCORE_UNDEFINED);
        }
        g = -child_value;
        MO_STATS_AFTER(move_list[move_idx].flip.pos, g);
        if (v < g) {
            v = g;
            if (alpha < v) {
#if USE_LOCAL_TT_STATISTICS
                local_tt_record_store(child_n_discs, tt, &nboard, true);
#endif
                tt->set_score(&nboard, v + ofs, 64);
#if USE_LOCAL_TT_STATISTICS && DOGAI_LOCAL_TT_EMPTIES_MASK
                tt->writer_player = nboard.player ^ solid;
#endif
                break;
            }
        }
#if USE_LOCAL_TT_STATISTICS
        local_tt_record_store(child_n_discs, tt, &nboard, false);
#endif
        tt->set_score(&nboard, -64, g + ofs);
#if USE_LOCAL_TT_STATISTICS && DOGAI_LOCAL_TT_EMPTIES_MASK
        tt->writer_player = nboard.player ^ solid;
#endif
    }
    return MO_STATS_RESULT(v);
}

/*
    @brief Get a final score with some empties (NWS)

    Search with move ordering for endgame and transposition tables.

    @param search               search information
    @param alpha                alpha value (beta value is alpha + 1)
    @param skipped              already passed?
    @param legal                for use of previously calculated legal bitboard
    @param cancellation         linked flags for terminating this search
    @return the final score
*/
int nega_alpha_end_nws(Search *search, int alpha, const End_nws_entry skipped, uint64_t legal, const Search_cancellation_context &cancellation) {
    if (end_nws_cancellation_requested(search, cancellation)) {
        return SCORE_UNDEFINED;
    }
    if (search->n_discs >= HW2 - END_SIMPLE_DEPTH) {
        return nega_alpha_end_simple_nws(search, alpha, skipped, legal, cancellation);
    }
    MO_STATS_END_FRAME(search, HW2 - search->n_discs, alpha + 1);
    EGAROUCID_COUNT_SEARCH_NODE(search);
    ALL_SPLIT_COUNT_NWS_VISIT();
    #if USE_SEARCH_STATISTICS
        ++search->n_nodes_discs[search->n_discs];
    #endif
    #if USE_END_SC
        if (end_nws_needs_sc(skipped)) {
            int stab_res = stability_cut_nws(search, alpha);
            if (stab_res != SCORE_UNDEFINED) {
                return MO_STATS_RESULT(stab_res);
            }
        }
    #endif
    if (legal == LEGAL_UNDEFINED) {
        legal = search->board.get_legal();
    }
    int v = -SCORE_INF;
    if (legal == 0ULL) {
        if (skipped) {
            return MO_STATS_RESULT(end_evaluate(&search->board));
        }
        search->pass_endsearch();
            MO_STATS_BEFORE();
            const int child_value = nega_alpha_end_nws(search, -alpha - 1, true, LEGAL_UNDEFINED, cancellation);
        search->pass_endsearch();
        return MO_STATS_RESULT(child_value == SCORE_UNDEFINED ? SCORE_UNDEFINED : -child_value);
    }
    int g;
    const int canput = pop_count_ull(legal);
    const uint32_t child_n_discs = search->n_discs + 1;
    LocalTTEntry *const child_lttable =
        lttable[HW2 - child_n_discs - END_FAST_DEPTH];
    Flip_value move_list[MID_TO_END_DEPTH];
#if DOGAI_LOCAL_TT_EMPTIES_MASK
    uint64_t solids[MID_TO_END_DEPTH];
#endif
    int idx = 0;
    for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
        calc_flip_value(&move_list[idx], &search->board, cell);
        if (move_list[idx].flip.flip == search->board.opponent) {
            return MO_STATS_RESULT(SCORE_MAX);
        }
        ++idx;
    }
#if DOGAI_LOCAL_TT_EMPTIES_MASK
    const Dogai_full_lines parent_full = dogai_local_tt_full_lines(search->board, child_n_discs);
#endif
#ifdef EGAROUCID_MO_STATS
    const uint_fast8_t mo_no_tt[] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
    MO_STATS_PREPARE(move_list, canput, mo_no_tt);
#endif
    uint64_t done = 0;
    if (canput > 1) {
        for (int i = 0; i < canput; ++i) {
            Flip_value *flip_value = move_list + i;
            flip_value->value = 0;
            search->move_endsearch(&flip_value->flip);
                Board nboard = search->board;
                // static_eval is unused in endgame move ordering.  Carry the
                // already-computed local-TT index with the move through sort.
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                const uint64_t solid = dogai_local_tt_child_solid(parent_full, nboard, flip_value->flip.pos);
                const int ofs = 2 * pop_count_ull(solid);
                solids[i] = solid;
                nboard.player ^= solid;
                nboard.opponent ^= solid;
                // The move's index rides above the table index.
                flip_value->static_eval = hash_bb(&nboard) | (i << LOCAL_TT_SIZE_BIT);
                LocalTTEntry *tt = child_lttable + (flip_value->static_eval & (LOCAL_TT_SIZE - 1));
#else
                constexpr int ofs = 0;
                flip_value->static_eval = hash_bb(&nboard);
                LocalTTEntry *tt = child_lttable + flip_value->static_eval;
#endif
#if USE_LOCAL_TT_STATISTICS
                local_tt_record_probe(child_n_discs, tt, &nboard);
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                local_tt_record_solid_probe(child_n_discs, solid);
#endif
#endif
                if (tt->cmp(&nboard)) {
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                    const int tt_lower = dogai_local_tt_bound(tt->lower, ofs);
                    const int tt_upper = dogai_local_tt_bound(tt->upper, ofs);
#else
                    const int tt_lower = tt->lower;
                    const int tt_upper = tt->upper;
#endif
#if USE_LOCAL_TT_STATISTICS
                    local_tt_record_hit(child_n_discs);
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                    const bool other_board = local_tt_record_other_board_hit(child_n_discs, tt, search->board.player);
#endif
#endif
                    if (alpha < tt_lower) {
#if USE_LOCAL_TT_STATISTICS
                        local_tt_record_lower_cut(child_n_discs);
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                        local_tt_record_other_board_cut(child_n_discs, other_board);
#endif
#endif
                        v = tt_lower;
                        search->undo_endsearch(&flip_value->flip);
                        return MO_STATS_RESULT(v);
                    }
                    if (tt_upper <= alpha) {
#if USE_LOCAL_TT_STATISTICS
                        local_tt_record_upper_cut(child_n_discs);
#if DOGAI_LOCAL_TT_EMPTIES_MASK
                        local_tt_record_other_board_cut(child_n_discs, other_board);
#endif
#endif
                        if (v < tt_upper) {
                            v = tt_upper;
                        }
                        done |= (1ULL << flip_value->flip.pos);
                        search->undo_endsearch(&flip_value->flip);
                        continue;
                    }
                }
                flip_value->n_legal = search->board.get_legal();
                int nm = get_n_moves_cornerX2(flip_value->n_legal);
                if (nm <= 1) {
                    MO_STATS_BEFORE();
                    const int child_value = nega_alpha_end_nws(search, -alpha - 1, false, flip_value->n_legal, cancellation);
                    search->undo_endsearch(&flip_value->flip);
                    if (child_value == SCORE_UNDEFINED) {
                        return MO_STATS_RESULT(SCORE_UNDEFINED);
                    }
                    g = -child_value;
                    MO_STATS_AFTER(flip_value->flip.pos, g);
                    if (v < g) {
                        v = g;
                        if (alpha < v) {
#if USE_LOCAL_TT_STATISTICS
                            local_tt_record_store(child_n_discs, tt, &nboard, true);
#endif
                            tt->set_score(&nboard, v + ofs, 64);
#if USE_LOCAL_TT_STATISTICS && DOGAI_LOCAL_TT_EMPTIES_MASK
                            tt->writer_player = nboard.player ^ solid;
#endif
                            return MO_STATS_RESULT(v);
                        }
                    }
#if USE_LOCAL_TT_STATISTICS
                    local_tt_record_store(child_n_discs, tt, &nboard, false);
#endif
                    tt->set_score(&nboard, -64, g + ofs);
#if USE_LOCAL_TT_STATISTICS && DOGAI_LOCAL_TT_EMPTIES_MASK
                    tt->writer_player = nboard.player ^ solid;
#endif
                    done |= (1ULL << flip_value->flip.pos);
                    continue;
                }
                flip_value->value += (MO_OFFSET_L_PM - nm) * W_END_NWS_MOBILITY;
                const int end_value = mid_evaluate_move_ordering_end(search);
                flip_value->value += (MO_OFFSET_L_PM - end_value) * W_END_NWS_VALUE;
#ifdef EGAROUCID_MO_METADATA
                flip_value->mo_value = end_value * SEARCH_SCORE_SCALE;
                flip_value->mo_weight = W_END_NWS_VALUE;
#endif
            search->undo_endsearch(&flip_value->flip);
        }
    }
    MO_STATS_END_SCORED(move_list, canput, done);
#if EGAROUCID_MO_END_NNUE_MIN_DEPTH > 0
    const uint_fast8_t r5_no_tt[] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
    mo_apply_end_nnue(search, move_list, canput, r5_no_tt, HW2 - search->n_discs);
#endif
    for (int move_idx = 0; move_idx < canput; ++move_idx) {
        swap_next_best_move(move_list, move_idx, canput);
        if ((1ULL << move_list[move_idx].flip.pos) & done) {
            continue;
        }
        search->move_endsearch(&move_list[move_idx].flip);
            Board nboard = search->board;
#if DOGAI_LOCAL_TT_EMPTIES_MASK
            const uint64_t solid = canput > 1
                ? solids[move_list[move_idx].static_eval >> LOCAL_TT_SIZE_BIT]
                : dogai_local_tt_child_solid(parent_full, nboard, move_list[move_idx].flip.pos);
            const int ofs = 2 * pop_count_ull(solid);
            nboard.player ^= solid;
            nboard.opponent ^= solid;
            const uint32_t ltt_index = canput > 1
                ? move_list[move_idx].static_eval & (LOCAL_TT_SIZE - 1)
                : hash_bb(&nboard);
#else
            constexpr int ofs = 0;
            const uint32_t ltt_index = canput > 1
                ? move_list[move_idx].static_eval
                : hash_bb(&nboard);
#endif
            LocalTTEntry *tt = child_lttable + ltt_index;
            MO_STATS_BEFORE();
            const int child_value = nega_alpha_end_nws(search, -alpha - 1, false, move_list[move_idx].n_legal, cancellation);
        search->undo_endsearch(&move_list[move_idx].flip);
        if (child_value == SCORE_UNDEFINED) {
            return MO_STATS_RESULT(SCORE_UNDEFINED);
        }
        g = -child_value;
        MO_STATS_AFTER(move_list[move_idx].flip.pos, g);
        if (v < g) {
            v = g;
            if (alpha < v) {
#if USE_LOCAL_TT_STATISTICS
                local_tt_record_store(child_n_discs, tt, &nboard, true);
#endif
                tt->set_score(&nboard, v + ofs, 64);
#if USE_LOCAL_TT_STATISTICS && DOGAI_LOCAL_TT_EMPTIES_MASK
                tt->writer_player = nboard.player ^ solid;
#endif
                break;
            }
        }
#if USE_LOCAL_TT_STATISTICS
        local_tt_record_store(child_n_discs, tt, &nboard, false);
#endif
        tt->set_score(&nboard, -64, g + ofs);
#if USE_LOCAL_TT_STATISTICS && DOGAI_LOCAL_TT_EMPTIES_MASK
        tt->writer_player = nboard.player ^ solid;
#endif
    }
    return MO_STATS_RESULT(v);
}
