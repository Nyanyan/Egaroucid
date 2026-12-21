// W5 observational PV diagnostics. Only the counters below are mutable outside
// the frame. Signal searches own fresh features, read the TT, and cannot store.
#pragma once
#include "pv_context.hpp"
#ifdef EGAROUCID_PV_STATS
#include <memory>
#include <mutex>
#include <vector>

constexpr int PV_SIGNAL_BASES = 12;
constexpr int PV_SIGNALS = 1 + 2 * PV_SIGNAL_BASES;
inline const char *pv_signal_names[PV_SIGNAL_BASES] = {
    "N", "T", "T_cost_tie", "T_cost_0.5", "T_cost_1",
    "S1_74", "S2_74", "S3_74", "S4_74", "S6_74", "S2_100", "S4_100"
};
struct Pv_rank_counts {
    uint64_t count = 0, rank1 = 0, rank2 = 0, rank3plus = 0, rank_sum = 0;
    void add(int rank) {
        ++count; rank_sum += rank;
        if (rank == 1) ++rank1;
        else if (rank == 2) ++rank2;
        else ++rank3plus;
    }
    void merge(const Pv_rank_counts &r) {
        count += r.count; rank1 += r.rank1; rank2 += r.rank2;
        rank3plus += r.rank3plus; rank_sum += r.rank_sum;
    }
};
struct Pv_stats_cell {
    uint64_t nodes = 0, tt[2] = {}, outcomes[3] = {}, ranked_exact = 0;
    uint64_t best_rank[4] = {}, first_best = 0, tt_exact[2] = {}, tt_best[2] = {};
    uint64_t spent[3][4] = {}, researches[3] = {}, samples = 0;
    uint64_t signal_nodes[PV_SIGNAL_BASES] = {}, signal_calls[PV_SIGNAL_BASES] = {};
    Pv_rank_counts ranks[PV_SIGNALS][2]; // all; non-TT when TT was wrong
    void merge(const Pv_stats_cell &c) {
        nodes += c.nodes; ranked_exact += c.ranked_exact; first_best += c.first_best; samples += c.samples;
        for (int j = 0; j < 2; ++j) { tt[j] += c.tt[j]; tt_exact[j] += c.tt_exact[j]; tt_best[j] += c.tt_best[j]; }
        for (int j = 0; j < 4; ++j) best_rank[j] += c.best_rank[j];
        for (int o = 0; o < 3; ++o) {
            outcomes[o] += c.outcomes[o]; researches[o] += c.researches[o];
            for (int j = 0; j < 4; ++j) spent[o][j] += c.spent[o][j];
        }
        for (int j = 0; j < PV_SIGNAL_BASES; ++j) { signal_nodes[j] += c.signal_nodes[j]; signal_calls[j] += c.signal_calls[j]; }
        for (int j = 0; j < PV_SIGNALS; ++j) for (int q = 0; q < 2; ++q) ranks[j][q].merge(c.ranks[j][q]);
    }
};
struct Pv_stats_thread { Pv_stats_cell cells[4][6]; };
// A shared split assigns each ordinal to just one worker. Its sidecar slots
// need no locks; the parent reads them only after every worker has retired.
struct Pv_parallel_work {
    int pos = MOVE_UNDEFINED;
    int value = SEARCH_SCORE_UNDEFINED;
    uint64_t low = 0, high = 0, wide = 0, researches = 0;
};
struct Pv_parallel_trace { Pv_parallel_work work[MAX_N_BRANCHES]; };
inline std::mutex pv_stats_mutex;
inline std::vector<std::unique_ptr<Pv_stats_thread>> pv_stats_threads;
inline Pv_stats_thread &pv_stats_local() {
    thread_local auto *local = [] {
        auto p = std::make_unique<Pv_stats_thread>();
        auto *raw = p.get();
        std::lock_guard lock(pv_stats_mutex);
        pv_stats_threads.push_back(std::move(p));
        return raw;
    }();
    return *local;
}
inline void pv_stats_reset() {
    std::lock_guard lock(pv_stats_mutex);
    for (auto &p : pv_stats_threads) *p = {};
}
inline void pv_stats_print() {
    std::lock_guard lock(pv_stats_mutex);
    Pv_stats_thread total;
    for (auto &p : pv_stats_threads) for (int k = 0; k < 4; ++k) for (int b = 0; b < 6; ++b) total.cells[k][b].merge(p->cells[k][b]);
    // The PV totals include roots, and the root-only rows expose that subset.
    for (int k = 0; k < 2; ++k) for (int b = 0; b < 6; ++b) total.cells[k][b].merge(total.cells[k + 2][b]);
    const char *kinds[] = {"mid_pv", "end_pv", "mid_root", "end_root"};
    const char *bands[] = {"2_6", "6_8", "8_12", "12_16", "16_24", "24_inf"};
    const char *outcomes[] = {"exact", "fail_high", "fail_low"};
    std::cerr << "pv_stats begin 1 sample " << EGAROUCID_PV_STATS_SAMPLE << " threads " << pv_stats_threads.size() << '\n';
    std::cerr << "pv_columns kind band nodes tt_best tt_unverified exact fail_high fail_low ranked_exact rank1 rank2 rank3 rank4plus first_best tt_best_exact tt_unverified_exact tt_best_final tt_unverified_final samples\n";
    std::cerr << "pv_work_columns kind band outcome first_nodes later_nws_low_nodes later_nws_high_nodes wide_nodes researches\n";
    std::cerr << "pv_rank_columns kind band signal subset count rank1 rank2 rank3plus rank_sum\n";
    std::cerr << "pv_cost_columns kind band signal diagnostic_nodes calls\n";
    for (int k = 0; k < 4; ++k) for (int b = 0; b < 6; ++b) {
        const auto &c = total.cells[k][b];
        std::cerr << "pv_counts " << kinds[k] << ' ' << bands[b] << ' ' << c.nodes << ' ' << c.tt[1] << ' ' << c.tt[0];
        for (auto n : c.outcomes) std::cerr << ' ' << n;
        std::cerr << ' ' << c.ranked_exact;
        for (auto n : c.best_rank) std::cerr << ' ' << n;
        std::cerr << ' ' << c.first_best << ' ' << c.tt_exact[1] << ' ' << c.tt_exact[0] << ' ' << c.tt_best[1] << ' ' << c.tt_best[0] << ' ' << c.samples << '\n';
        for (int o = 0; o < 3; ++o) {
            std::cerr << "pv_work " << kinds[k] << ' ' << bands[b] << ' ' << outcomes[o];
            for (auto n : c.spent[o]) std::cerr << ' ' << n;
            std::cerr << ' ' << c.researches[o] << '\n';
        }
        for (int s = 0; s < PV_SIGNALS; ++s) for (int q = 0; q < 2; ++q) {
            const auto &r = c.ranks[s][q];
            if (!r.count) continue;
            const std::string name = s == 0 ? "current" : std::string(pv_signal_names[(s - 1) / 2]) + ((s - 1) % 2 ? "_F1" : "_TTfirst");
            std::cerr << "pv_rank " << kinds[k] << ' ' << bands[b] << ' ' << name << ' ' << (q ? "nonTT_when_TT_wrong" : "all")
                << ' ' << r.count << ' ' << r.rank1 << ' ' << r.rank2 << ' ' << r.rank3plus << ' ' << r.rank_sum << '\n';
        }
        for (int s = 0; s < PV_SIGNAL_BASES; ++s) if (c.signal_calls[s])
            std::cerr << "pv_cost " << kinds[k] << ' ' << bands[b] << ' ' << pv_signal_names[s] << ' ' << c.signal_nodes[s] << ' ' << c.signal_calls[s] << '\n';
    }
    std::cerr << "pv_stats end\n";
}

class Pv_legacy_stats_frame {
    Search *search;
    Pv_stats_cell *cell = nullptr;
    int alpha, beta, depth, ordering_alpha, ordering_beta;
    bool end;
    uint_fast8_t tt_move = MOVE_UNDEFINED;
    Tt_move_kind tt_kind = Tt_move_kind::UNVERIFIED;
    Flip_value children[MAX_N_BRANCHES];
    int n = 0, count = 0, order[MAX_N_BRANCHES];
    int best = MOVE_UNDEFINED, best_value = -SEARCH_SCORE_INF;
    uint64_t start = 0, spent[4] = {}, researches = 0;
    bool complete = false;
    int64_t scores[PV_SIGNAL_BASES][MAX_N_BRANCHES] = {};

    void rank_signal(int s, int final, const int *permutation) {
        int rank = 0, other = 0;
        for (int p = 0; p < n; ++p) {
            const int move = children[permutation[p]].flip.pos;
            ++rank;
            if (move != tt_move) ++other;
            if (move == final) {
                cell->ranks[s][0].add(rank);
                if (tt_move != MOVE_UNDEFINED && tt_move != final) cell->ranks[s][1].add(other);
                break;
            }
        }
    }
    void compute_signals() {
        // This guard blocks every TT registration, nested diagnostics and any
        // optional observational counters. No production Search is passed down.
        Pv_diagnostic_scope readonly;
        Search shadow(&search->board, search->mpc_level, false, false);
        shadow.root_n_discs = search->root_n_discs;
        shadow.move_ordering_policy = search->move_ordering_policy;
        // Signal S measures the ordinary NNUE search, including at exact
        // endgame nodes whose production auxiliary policy selects Decay.
        shadow.move_ordering_policy.auxiliary_model = Move_ordering_model::ordinary;
        shadow.move_ordering_policy.auxiliary_max_depth = 0;
        shadow.pv_extension_empties = PV_EXTENSION_DISABLED;
        const int d = pv_ordering_depth(search, n, depth, end);
        const int a = -std::min(SEARCH_SCORE_MAX, ordering_beta + MOVE_ORDERING_VALUE_OFFSET_BETA);
        const int b = -std::max(-SEARCH_SCORE_MAX, ordering_alpha - MOVE_ORDERING_VALUE_OFFSET_ALPHA);
        bool searching = true;
        for (int i = 0; i < n; ++i) {
            shadow.move(&children[i].flip);
            const int value = mid_evaluate_nnue<SEARCH_SCORE_SCALE>(&shadow, INT_MIN, Nnue_lazy_site::diagnostic);
            scores[0][i] = -int64_t(value) * 128;
            ++cell->signal_nodes[0]; ++cell->signal_calls[0];
            int estimate, cost = 0;
            const bool has = transposition_table.get_ordering_bound_estimate(&shadow, shadow.board.hash(), d, &estimate, &cost);
            if (!has) { estimate = mid_evaluate_for_ordering(&shadow); ++cell->signal_nodes[1]; }
            scores[1][i] = -int64_t(estimate) * 128;
            scores[2][i] = scores[1][i] + cost; // lexicographic, cost <= 64
            scores[3][i] = scores[1][i] + 64LL * SEARCH_SCORE_SCALE * cost;
            scores[4][i] = scores[1][i] + 128LL * SEARCH_SCORE_SCALE * cost;
            for (int s = 1; s <= 4; ++s) ++cell->signal_calls[s];
            const int ds[] = {1, 2, 3, 4, 6, 2, 4};
            for (int j = 0; j < (end ? 7 : 5); ++j) {
                const uint64_t before = shadow.n_nodes;
                const int v = pv_shallow_value(&shadow, a, b, ds[j], end, j < 5 ? MPC_74_LEVEL : MPC_100_LEVEL,
                    shadow.board.get_legal(), &searching);
                scores[5 + j][i] = -int64_t(v) * 128;
                cell->signal_nodes[5 + j] += shadow.n_nodes - before;
                ++cell->signal_calls[5 + j];
            }
            shadow.undo(&children[i].flip);
        }
        // T and its cost variants share a single estimate computation.
        for (int s = 2; s <= 4; ++s) cell->signal_nodes[s] = cell->signal_nodes[1];
    }
    void sample(int final) {
        ++cell->samples;
        int permutation[MAX_N_BRANCHES];
        for (int p = 0; p < n; ++p) {
            permutation[p] = 0;
            for (int i = 0; i < n; ++i) if (children[i].flip.pos == order[p]) { permutation[p] = i; break; }
        }
        rank_signal(0, final, permutation);
        for (int s = 0; s < (end ? PV_SIGNAL_BASES : PV_SIGNAL_BASES - 2); ++s) for (int variant = 0; variant < 2; ++variant) {
            for (int i = 0; i < n; ++i) permutation[i] = i;
            auto score = [&](int i) -> int64_t {
                if (children[i].flip.pos == tt_move && (!variant || tt_kind == Tt_move_kind::BEST)) return INT64_MAX;
                return scores[s][i];
            };
            // Same selection-sort displacement on ties as the actual engine.
            for (int p = 0; p < n; ++p) {
                int top = p;
                for (int j = p + 1; j < n; ++j) if (score(permutation[top]) < score(permutation[j])) top = j;
                std::swap(permutation[p], permutation[top]);
            }
            rank_signal(1 + 2 * s + variant, final, permutation);
        }
    }
public:
    Pv_legacy_stats_frame(Search *s, int d, bool e, int a, int b, bool root, bool enabled = true)
        : search(s), alpha(a), beta(b), depth(d), ordering_alpha(a), ordering_beta(b), end(e) {
        if (!enabled || pv_diagnostic_active || depth < 2 || beta <= alpha + 1) return;
        const int band = depth < 6 ? 0 : depth < 8 ? 1 : depth < 12 ? 2 : depth < 16 ? 3 : depth < 24 ? 4 : 5;
        cell = &pv_stats_local().cells[(end ? 1 : 0) + (root ? 2 : 0)][band];
        ++cell->nodes;
        uint_fast8_t moves[2] = {MOVE_UNDEFINED, MOVE_UNDEFINED};
        transposition_table.get_moves_any_level_with_kind(&search->board, search->board.hash(), moves, &tt_kind);
        if (moves[0] < HW2 && (search->board.get_legal() & (1ULL << moves[0]))) {
            tt_move = moves[0];
            ++cell->tt[int(tt_kind)];
        }
    }
    void prepare(const Flip_value *list, int size, const uint_fast8_t *moves, Tt_move_kind kind) {
        if (!cell) return;
        n = size;
        std::copy(list, list + n, children);
        if (tt_move != MOVE_UNDEFINED) --cell->tt[int(tt_kind)];
        tt_move = MOVE_UNDEFINED;
        // A TT move only counts if it is a legal child in this root/node.
        for (int i = 0; i < n; ++i) if (children[i].flip.pos == moves[0]) tt_move = moves[0];
        tt_kind = kind;
        if (tt_move != MOVE_UNDEFINED) ++cell->tt[int(tt_kind)];
        // Capture all signals before the first production child changes the
        // TT. Computing them after the node returns would give T and S the
        // answer from that same completed search. Exact-node sampling and
        // rank accounting happen at result(); costs include discarded probes.
        compute_signals();
    }
    void ordering_window(int a, int b) { ordering_alpha = a; ordering_beta = b; }
    void before() { if (cell) start = search->n_nodes; }
    // category 0: first wide child; 1/2: later NWS; 3: wide re-search.
    void after(int category, int value = 0, int child_alpha = 0) {
        if (!cell) return;
        if (category == 1) category = value > child_alpha ? 2 : 1;
        spent[category] += search->n_nodes - start;
        if (category == 3) ++researches;
    }
    void child(int pos, int value) {
        if (!cell || value == SEARCH_SCORE_UNDEFINED || -value == SEARCH_SCORE_UNDEFINED) return;
        bool seen = false;
        for (int p = 0; p < count; ++p) seen |= order[p] == pos;
        if (!seen && count < MAX_N_BRANCHES) order[count++] = pos;
        if (best_value < value) { best_value = value; best = pos; }
    }
    void parallel(const Pv_parallel_trace &trace) {
        if (!cell) return;
        for (const auto &w : trace.work) if (w.pos != MOVE_UNDEFINED) {
            spent[1] += w.low; spent[2] += w.high; spent[3] += w.wide;
            researches += w.researches;
            child(w.pos, w.value);
        }
    }
    int result(int value, int final = MOVE_UNDEFINED) {
        if (!cell || complete || value == SEARCH_SCORE_UNDEFINED || -value == SEARCH_SCORE_UNDEFINED) return value;
        complete = true;
        const int outcome = value >= beta ? 1 : value <= alpha ? 2 : 0;
        ++cell->outcomes[outcome];
        for (int j = 0; j < 4; ++j) cell->spent[outcome][j] += spent[j];
        cell->researches[outcome] += researches;
        if (outcome) return value;
        if (final == MOVE_UNDEFINED) final = best;
        int rank = 0;
        for (int p = 0; p < count; ++p) if (order[p] == final) { rank = p + 1; break; }
        if (!rank) return value; // terminal, pass, stability, aspiration wrapper
        ++cell->ranked_exact;
        ++cell->best_rank[std::min(3, rank - 1)];
        cell->first_best += rank == 1;
        if (tt_move != MOVE_UNDEFINED) {
            ++cell->tt_exact[int(tt_kind)];
            cell->tt_best[int(tt_kind)] += tt_move == final;
        }
        if (count == n && n && cell->ranked_exact % EGAROUCID_PV_STATS_SAMPLE == 0) sample(final);
        return value;
    }
};
#endif // EGAROUCID_PV_STATS
#include "pv_feature_log.hpp"
#if defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
class Pv_stats_frame {
#ifdef EGAROUCID_PV_STATS
    Pv_legacy_stats_frame legacy;
#endif
#if defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
    Pv_feature_frame features;
#endif
public:
    Pv_stats_frame(Search *s,int d,bool e,int a,int b,bool r,bool on)
#ifdef EGAROUCID_PV_STATS
      : legacy(s,d,e,a,b,r,on)
#if defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
      , features(s,d,e,a,b,r,on)
#endif
#else
      : features(s,d,e,a,b,r,on)
#endif
    {}
    void prepare(const Flip_value *l,int n,const uint_fast8_t *m,Tt_move_kind k) {
#ifdef EGAROUCID_PV_STATS
        legacy.prepare(l,n,m,k);
#endif
#if defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
        features.prepare(l,n,m,k);
#endif
    }
    void ordering_window(int a,int b) {
#ifdef EGAROUCID_PV_STATS
        legacy.ordering_window(a,b);
#endif
#if defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
        features.ordering_window(a,b);
#endif
    }
    void before() {
#ifdef EGAROUCID_PV_STATS
        legacy.before();
#endif
#if defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
        features.before();
#endif
    }
    void after(int c,int v,int a) {
#ifdef EGAROUCID_PV_STATS
        legacy.after(c,v,a);
#endif
#if defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
        features.after(c,v,a);
#endif
    }
    void child(int p,int v) {
#ifdef EGAROUCID_PV_STATS
        legacy.child(p,v);
#endif
#if defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
        features.child(p,v);
#endif
    }
    void parallel(const Pv_parallel_trace &t) {
#ifdef EGAROUCID_PV_STATS
        legacy.parallel(t);
#endif
#if defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
        features.parallel(t);
#endif
    }
    int result(int v,int m = MOVE_UNDEFINED) {
#ifdef EGAROUCID_PV_STATS
        legacy.result(v,m);
#endif
#if defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
        features.result(v,m);
#endif
        return v;
    }
    void score(Flip_value *l,int n) {
#if defined(EGAROUCID_PV_MO_SCORED)
        features.score(l,n);
#endif
    }
#ifdef EGAROUCID_PV_FEATURES
    void kernel(const Pv_last4_trace &trace) { features.kernel(trace); }
#endif
};
#define PV_STATS_FRAME(s,d,e,a,b,r,on) Pv_stats_frame pv_frame(s,d,e,a,b,r,on)
#define PV_STATS_PREPARE(l,n,m,k) pv_frame.prepare(l,n,m,k)
#define PV_STATS_ORDERING_WINDOW(a,b) pv_frame.ordering_window(a,b)
#define PV_STATS_BEFORE() pv_frame.before()
#define PV_STATS_AFTER(c,v,a) pv_frame.after(c,v,a)
#define PV_STATS_CHILD(p,v) pv_frame.child(p,v)
#define PV_STATS_RESULT(v) pv_frame.result(v)
#define PV_STATS_FINAL(v,m) pv_frame.result(v,m)
#define PV_STATS_SCORE(l,n) pv_frame.score(l,n)
#define PV_STATS_PARENT_ARG , &pv_frame
#define PV_STATS_PARENT_PARAM , Pv_stats_frame *pv_parent = nullptr
#define PV_STATS_PARENT_FORWARD , pv_parent
#else
#define PV_STATS_FRAME(s,d,e,a,b,r,on)
#define PV_STATS_PREPARE(l,n,m,k)
#define PV_STATS_ORDERING_WINDOW(a,b)
#define PV_STATS_BEFORE()
#define PV_STATS_AFTER(c,v,a)
#define PV_STATS_CHILD(p,v)
#define PV_STATS_RESULT(v) (v)
#define PV_STATS_FINAL(v,m) (v)
#define PV_STATS_SCORE(l,n)
#define PV_STATS_PARENT_ARG
#define PV_STATS_PARENT_PARAM
#define PV_STATS_PARENT_FORWARD
#endif
