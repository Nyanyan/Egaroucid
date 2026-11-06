// Optional observational move-ordering diagnostics. No production state is changed.
#pragma once
#include "setting.hpp"
#ifdef EGAROUCID_MO_STATS
#include <memory>
#include <mutex>
#include <vector>

struct Mo_stats_cell {
    uint64_t nodes = 0, fail_high = 0, child_fail_high = 0, no_child_fail_high = 0;
    uint64_t index[4] = {}, tt_index[4] = {}, preceding_nodes = 0;
    uint64_t samples = 0, nnue_calls = 0;
    uint64_t ranks[16][MAX_N_BRANCHES] = {};
};
struct Mo_stats_thread { Mo_stats_cell cell[3][4]; };
inline std::mutex mo_stats_mutex;
inline std::vector<std::unique_ptr<Mo_stats_thread>> mo_stats_threads;
inline Mo_stats_thread &mo_stats_local() {
    thread_local auto *local = [] {
        auto entry = std::make_unique<Mo_stats_thread>();
        auto *ptr = entry.get();
        std::lock_guard lock(mo_stats_mutex);
        mo_stats_threads.push_back(std::move(entry));
        return ptr;
    }();
    return *local;
}
inline void mo_stats_reset() {
    std::lock_guard lock(mo_stats_mutex);
    for (auto &thread : mo_stats_threads) *thread = {};
}
inline void mo_stats_print() {
    std::lock_guard lock(mo_stats_mutex);
    const char *kind[] = {"mid_nws", "mid_pv", "end_nws"};
    const char *band[] = {"6_8", "8_12", "12_16", "16_inf"};
    const char *rule[] = {"baseline", "R1", "R2_m2_d1", "R2_m2_d2", "R2_m2_d4",
        "R2_m3_d1", "R2_m3_d2", "R2_m3_d4", "R3_R1", "R3_R2_m2_d1",
        "R3_R2_m2_d2", "R3_R2_m2_d4", "R3_R2_m3_d1", "R3_R2_m3_d2", "R3_R2_m3_d4", "R4"};
    std::cerr << "mo_stats begin 1 threads " << mo_stats_threads.size() << '\n'
        << "mo_columns thread kind depth nodes fail_high child_fail_high no_child_fail_high fh1 fh2 fh3 fh4plus tt1 tt2 tt3 tt4plus preceding_child_nodes samples diagnostic_nnue_calls\n";
    for (size_t t = 0; t < mo_stats_threads.size(); ++t) for (int k = 0; k < 3; ++k) for (int b = 0; b < 4; ++b) {
        const auto &c = mo_stats_threads[t]->cell[k][b];
        std::cerr << "mo_counts " << t << ' ' << kind[k] << ' ' << band[b] << ' ' << c.nodes << ' '
            << c.fail_high << ' ' << c.child_fail_high << ' ' << c.no_child_fail_high;
        for (auto x : c.index) std::cerr << ' ' << x;
        for (auto x : c.tt_index) std::cerr << ' ' << x;
        std::cerr << ' ' << c.preceding_nodes << ' ' << c.samples << ' ' << c.nnue_calls << '\n';
        for (int r = 0; r < 16; ++r) for (int rank = 0; rank < MAX_N_BRANCHES; ++rank)
            if (c.ranks[r][rank]) std::cerr << "mo_rank " << t << ' ' << kind[k] << ' ' << band[b] << ' '
                << rule[r] << ' ' << rank + 1 << ' ' << c.ranks[r][rank] << '\n';
    }
    std::cerr << "mo_stats end\n";
}

class Mo_stats_frame {
    Search *search;
    Mo_stats_cell *cell = nullptr;
    int kind, beta, undefined, count = 0, n = 0;
    uint_fast8_t moves[2] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
    uint64_t start = 0, preceding = 0;
    bool child_failed = false, have_scores = false;
    Flip_value children[MAX_N_BRANCHES];

    void sample(int failed) {
        ++cell->samples;
        // A fresh Search owns all evaluation features and NNUE cache lanes.
        // It neither touches the TT nor shares mutable state with the search.
        Search shadow(&search->board, search->mpc_level, false, false);
        int network[MAX_N_BRANCHES], baseline[MAX_N_BRANCHES];
        for (int i = 0; i < n; ++i) {
            Flip flip;
            calc_flip(&flip, &shadow.board, children[i].flip.pos);
            shadow.move(&flip);
            network[i] = mid_evaluate_nnue<SEARCH_SCORE_SCALE>(&shadow, INT_MIN, Nnue_lazy_site::diagnostic);
            shadow.undo(&flip);
            ++cell->nnue_calls;
            baseline[i] = children[i].value;
        }
        // A first TT-child cutoff precedes normal scoring: its rank is fixed
        // at one under every rule, so no speculative scoring is necessary.
        if (kind == 2 || !have_scores) {
            for (auto &hist : cell->ranks) ++hist[std::min(MAX_N_BRANCHES - 1, count - 1)];
            return;
        }
        for (int rule = 0; rule < 16; ++rule) {
            int order[MAX_N_BRANCHES], scores[MAX_N_BRANCHES];
            for (int i = 0; i < n; ++i) { order[i] = i; scores[i] = baseline[i]; }
            const bool r3 = rule >= 8 && rule <= 14;
            const int base_rule = r3 ? rule - 7 : rule;
            const bool applicable = (!r3 || moves[0] == MOVE_UNDEFINED) &&
                ((kind == 0 && base_rule >= 1 && base_rule <= 7) || (kind == 1 && rule == 15));
            if (applicable && (base_rule == 1 || rule == 15)) {
                for (int i = 0; i < n; ++i)
                    if (children[i].flip.flip && children[i].flip.pos != moves[0] && children[i].flip.pos != moves[1] && !children[i].mo_tt_value)
                        scores[i] += mo_value_term(network[i], children[i].mo_weight) - mo_value_term(children[i].mo_value, children[i].mo_weight);
                mo_sort_indices(order, n, scores);
            } else if (applicable) {
                const int m = base_rule <= 4 ? 2 : 3;
                const int delta = 1 << ((base_rule - 2) % 3);
                int selected[MAX_N_BRANCHES];
                if (mo_close_top(children, n, moves, m, delta, selected, scores)) {
                    mo_sort_indices(order, n, baseline);
                    for (int j = 0; j < m; ++j) {
                        const int i = selected[j];
                        scores[i] += mo_value_term(network[i], children[i].mo_weight) - mo_value_term(children[i].mo_value, children[i].mo_weight);
                    }
                    mo_sort_indices(selected, m, scores);
                    int next = 0;
                    for (int rank = 0; rank < n; ++rank) {
                        const auto &c = children[order[rank]];
                        if (c.flip.flip && c.flip.pos != moves[0] && c.flip.pos != moves[1] && next < m)
                            order[rank] = selected[next++];
                    }
                } else mo_sort_indices(order, n, baseline);
            } else mo_sort_indices(order, n, baseline);
            for (int rank = 0; rank < n; ++rank)
                if (children[order[rank]].flip.pos == failed) { ++cell->ranks[rule][rank]; break; }
        }
    }
public:
    Mo_stats_frame(Search *s, int depth, int k, int beta_, bool discs = false) : search(s), kind(k), beta(beta_), undefined(discs ? SCORE_UNDEFINED : SEARCH_SCORE_UNDEFINED) {
        if (depth >= 6 && kind >= 0) {
            const int band = depth < 8 ? 0 : depth < 12 ? 1 : depth < 16 ? 2 : 3;
            cell = &mo_stats_local().cell[kind][band];
            ++cell->nodes;
        }
    }
    void prepare(const Flip_value *list, int size, const uint_fast8_t *tt) {
        if (!cell) return;
        n = size; moves[0] = tt[0]; moves[1] = tt[1];
        std::copy(list, list + n, children);
    }
    void scored(const Flip_value *list, int size) {
        if (!cell) return;
        have_scores = true;
        for (int i = 0; i < size; ++i) for (int j = 0; j < n; ++j)
            if (list[i].flip.pos == children[j].flip.pos) {
                children[j] = list[i];
                // An already searched TT child remains a fixed first slot.
                if (children[j].flip.pos == moves[0]) children[j].value = W_1ST_MOVE;
                else if (children[j].flip.pos == moves[1]) children[j].value = W_2ND_MOVE;
                break;
            }
    }
    void before_child() { if (cell) start = search->n_nodes; }
    void after_child(int pos, int value) {
        if (!cell || value == undefined || -value == undefined) return;
        ++count;
        if (value >= beta && !child_failed) {
            child_failed = true;
            ++cell->child_fail_high;
            const int bucket = std::min(3, count - 1);
            ++cell->index[bucket];
            cell->tt_index[bucket] += pos == moves[0] || pos == moves[1];
            cell->preceding_nodes += preceding;
            if (cell->child_fail_high % 100 == 0) sample(pos);
        } else preceding += search->n_nodes - start;
    }
    int result(int value) {
        if (cell && value != undefined && value >= beta) {
            ++cell->fail_high;
            if (!child_failed) ++cell->no_child_fail_high;
        }
        return value;
    }
};
#define MO_STATS_FRAME(s, d, k, b) Mo_stats_frame mo_frame(s, d, k, b)
#define MO_STATS_END_FRAME(s, d, b) Mo_stats_frame mo_frame(s, d, 2, b, true)
#define MO_STATS_PREPARE(list, n, moves) mo_frame.prepare(list, n, moves)
#define MO_STATS_SCORED(list, n) mo_frame.scored(list, n)
#define MO_STATS_BEFORE() mo_frame.before_child()
#define MO_STATS_AFTER(pos, value) mo_frame.after_child(pos, value)
#define MO_STATS_RESULT(value) mo_frame.result(value)
#else
#define MO_STATS_FRAME(s, d, k, b)
#define MO_STATS_END_FRAME(s, d, b)
#define MO_STATS_PREPARE(list, n, moves)
#define MO_STATS_SCORED(list, n)
#define MO_STATS_BEFORE()
#define MO_STATS_AFTER(pos, value)
#define MO_STATS_RESULT(value) (value)
#endif
