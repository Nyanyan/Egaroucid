#pragma once
#include "pv_features.hpp"
#if defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
#ifndef EGAROUCID_PV_FEATURES_NNUE_EVERY
#define EGAROUCID_PV_FEATURES_NNUE_EVERY 1
#endif
#ifndef EGAROUCID_PV_FEATURES_SHALLOW_MID_EVERY
#define EGAROUCID_PV_FEATURES_SHALLOW_MID_EVERY 4
#endif
#ifndef EGAROUCID_PV_FEATURES_SHALLOW_END_EVERY
#define EGAROUCID_PV_FEATURES_SHALLOW_END_EVERY 1
#endif
static_assert(EGAROUCID_PV_FEATURES_NNUE_EVERY >= 0 && EGAROUCID_PV_FEATURES_SHALLOW_MID_EVERY >= 0 && EGAROUCID_PV_FEATURES_SHALLOW_END_EVERY >= 0);
#ifndef EGAROUCID_PV_STATS
struct Pv_parallel_work {
    int pos = MOVE_UNDEFINED, value = SEARCH_SCORE_UNDEFINED;
    uint64_t low = 0, high = 0, wide = 0, researches = 0;
};
struct Pv_parallel_trace { Pv_parallel_work work[MAX_N_BRANCHES]; };
#endif
struct Pv_feature_thread {
    std::ostringstream buffer;
    uint64_t sampling[2][6] = {};
};
inline std::mutex pv_feature_mutex;
inline std::vector<std::unique_ptr<Pv_feature_thread>> pv_feature_threads;
inline std::atomic<uint64_t> pv_feature_node_id{0};
inline int pv_feature_position = 0;
inline Pv_feature_thread &pv_feature_local() {
    thread_local auto *p = [] {
        auto item = std::make_unique<Pv_feature_thread>(); auto *raw = item.get();
        std::lock_guard lock(pv_feature_mutex); pv_feature_threads.push_back(std::move(item)); return raw;
    }(); return *p;
}
#ifdef EGAROUCID_PV_FEATURES
inline std::ofstream pv_feature_file;
inline void pv_features_begin() {
    const char *path = std::getenv("EGAROUCID_PV_FEATURES_FILE");
#ifdef EGAROUCID_PV_FEATURES_FILE
    if (!path || !*path) path = EGAROUCID_PV_FEATURES_FILE;
#endif
    if (!path || !*path) { std::cerr << "[FATAL] EGAROUCID_PV_FEATURES_FILE is required\n"; std::exit(1); }
    pv_feature_file.open(path, std::ios::out | std::ios::trunc);
    if (!pv_feature_file) { std::cerr << "[FATAL] cannot create PV feature CSV\n"; std::exit(1); }
    pv_feature_position = 0; pv_feature_node_id = 0;
    pv_feature_file << "position,node,type,root,depth,ply,n_discs,alpha,beta,outcome,best,move,searched,result,value,nodes,order,tt_move_depth,tt_move_mpc,tt_entry_depth,tt_entry_mpc,nnue_cost,s1_cost,s2_cost,s4_cost,s6_cost";
    for (auto name : pv_feature_names) pv_feature_file << ',' << name;
    pv_feature_file << '\n';
}
inline void pv_features_flush() {
    std::lock_guard lock(pv_feature_mutex);
    for (auto &p : pv_feature_threads) { pv_feature_file << p->buffer.str(); p->buffer.str(""); p->buffer.clear(); }
    pv_feature_file.flush();
    if (!pv_feature_file) { std::cerr << "[FATAL] PV feature CSV write failed\n"; std::exit(1); }
    ++pv_feature_position;
}
#endif

class Pv_feature_frame {
    struct Child {
        Flip_value move;
        Pv_feature_vector x;
        int order = 0, relation = 0, value = SEARCH_SCORE_UNDEFINED;
        uint64_t nodes = 0;
    };
    Search *search;
    int depth, alpha, beta, ply, discs;
    bool end, root, active, finished = false;
    uint64_t id = 0, start = 0, pending = 0;
    int count = 0, relation = 0;
    Tt_move_tuple tt;
    Pv_feature_cost cost;
    std::vector<Child> children;
#ifdef EGAROUCID_PV_MO_SCORED
    const Pv_scored_band *model = nullptr;
#endif
public:
    Pv_feature_frame(Search *s, int d, bool e, int a, int b, bool r, bool enabled)
        : search(s), depth(d), alpha(a), beta(b), ply(s->n_discs-s->root_n_discs), discs(s->n_discs),
          end(e), root(r), active(enabled && !pv_diagnostic_active && d >= 2 && b > a+1) {
        if (!active) return;
#ifdef EGAROUCID_PV_MO_SCORED
        model = pv_scored_config(d,e);
#ifndef EGAROUCID_PV_FEATURES
        if (!model || model->current_order) { active = false; return; }
#endif
#endif
        id = ++pv_feature_node_id;
        transposition_table.get_move_tuple(&s->board, s->board.hash(), &tt);
        Flip_value list[MAX_N_BRANCHES]; int n = 0;
        uint64_t legal = s->board.get_legal();
        for (auto p = first_bit(&legal); legal; p = next_bit(&legal)) calc_flip_value(&list[n++], &s->board,p);
        if (!n) return;
        Pv_optional_groups groups;
#ifdef EGAROUCID_PV_FEATURES
        const auto tick = ++pv_feature_local().sampling[int(e)][pv_band(d)];
        const int ne = EGAROUCID_PV_FEATURES_NNUE_EVERY;
        const int se = e ? EGAROUCID_PV_FEATURES_SHALLOW_END_EVERY : EGAROUCID_PV_FEATURES_SHALLOW_MID_EVERY;
        groups.nnue = ne && tick % ne == 0;
        if (se && tick % se == 0) {
            groups.shallow[0] = !e; groups.shallow[1] = true;
            groups.shallow[2] = groups.shallow[3] = e;
        }
#endif
#ifdef EGAROUCID_PV_MO_SCORED
        if (model && !model->current_order) {
            groups.nnue |= model->optional.nnue;
            for (int j = 0; j < 4; ++j) groups.shallow[j] |= model->optional.shallow[j];
        }
#endif
        std::vector<Pv_feature_vector> features(n);
        pv_fill_features(s,list,n,d,e,a,b,tt,groups,features.data(),&cost);
#if defined(EGAROUCID_PV_MO_SCORED) && !defined(EGAROUCID_PV_FEATURES)
        // Deployed scoring: the probes ran on a shadow Search; their nodes are search work, so count them
        // (the logging build leaves node counts identical to the default build).
        for (auto z : cost.shallow) s->n_nodes += z;
#endif
        for (int i = 0; i < n; ++i) { Child c; c.move = list[i]; c.x = features[i]; children.push_back(c); }
    }
    void prepare(const Flip_value *, int, const uint_fast8_t *, Tt_move_kind) {}
    void ordering_window(int,int) {}
    void before() { if (active) start = search->n_nodes; }
    void after(int category, int v, int a) {
        if (!active) return;
        pending += search->n_nodes - start;
        relation = category == 1 ? (v <= a ? -1 : 1) : v <= a ? -1 : v >= beta ? 1 : 0;
    }
    void child(int pos, int v) {
        if (!active) return;
        for (auto &c : children) if (c.move.flip.pos == pos) {
            if (v >= -SEARCH_SCORE_MAX && v <= SEARCH_SCORE_MAX) {
                if (!c.order) c.order = ++count;
                c.value = v; c.relation = relation; c.nodes += pending;
            }
            pending = 0; return;
        }
        pending = 0;
    }
    void parallel(const Pv_parallel_trace &trace) {
        if (!active) return;
        for (const auto &w : trace.work) if (w.pos != MOVE_UNDEFINED) {
            pending = w.low + w.high + w.wide;
            relation = w.wide ? (w.value >= beta ? 1 : 0) : w.high ? 1 : -1;
            child(w.pos,w.value);
        }
    }
#ifdef EGAROUCID_PV_FEATURES
    void kernel(const Pv_last4_trace &trace) {
        for (int i = 0; i < trace.count; ++i) {
            const auto &c = trace.children[i]; pending = c.nodes; relation = c.relation;
            child(c.pos,search_score_from_disc(c.value));
        }
    }
#endif
    int result(int v, int best = MOVE_UNDEFINED) {
        if (!active || finished || v < -SEARCH_SCORE_MAX || v > SEARCH_SCORE_MAX) return v;
        finished = true;
#ifdef EGAROUCID_PV_FEATURES
        if (best == MOVE_UNDEFINED) {
            int top = -SEARCH_SCORE_INF;
            for (const auto &c : children) if (c.order && c.value > top) { top = c.value; best = c.move.flip.pos; }
            if (v == SEARCH_SCORE_MAX) for (const auto &c : children)
                if (c.move.flip.flip == search->board.opponent) { best = c.move.flip.pos; break; }
        }
        auto &out = pv_feature_local().buffer;
        out << std::setprecision(9);
        const char *outcome = v <= alpha ? "fail_low" : v >= beta ? "fail_high" : "exact";
        for (const auto &c : children) {
            out << pv_feature_position << ',' << id << ',' << (end ? "end" : "mid") << ',' << root << ',' << depth << ',' << ply << ',' << discs
                << ',' << pv_discs(alpha) << ',' << pv_discs(beta) << ',' << outcome << ',' << best << ',' << int(c.move.flip.pos)
                << ',' << bool(c.order) << ',' << (c.order ? c.relation < 0 ? "low" : c.relation > 0 ? "high" : "exact" : "unknown") << ',';
            if (c.order) out << pv_discs(c.value); else out << "nan";
            out << ',' << c.nodes << ',' << c.order << ',' << tt.move_depth << ',' << tt.move_mpc << ',' << tt.entry_depth << ',' << tt.entry_mpc
                << ',' << cost.nnue;
            for (auto z : cost.shallow) out << ',' << z;
            for (auto x : c.x) out << ',' << x;
            out << '\n';
        }
#endif
        return v;
    }
    void score(Flip_value *list, int n) {
#ifdef EGAROUCID_PV_MO_SCORED
        if (!active || !model || model->current_order) return;
        std::vector<std::pair<double,int>> scores;
        for (int i = 0; i < n; ++i) if (list[i].flip.flip) {
            double score = 0;
            for (const auto &c : children) if (c.move.flip.pos == list[i].flip.pos) {
                for (int j = 0; j < PF_COUNT; ++j) if (model->weights[j] != 0) {
                    if (!std::isfinite(c.x[j])) {
                        // A probe returns undefined only when the whole search is being stopped
                        // (global_searching false); that node's result is discarded, so leave the order.
                        if (!global_searching) return;
                        std::cerr << "[FATAL] scored PV weight requires disabled feature\n"; std::exit(1);
                    }
                    score += model->weights[j]*c.x[j];
                }
                break;
            }
            if (!std::isfinite(score)) { std::cerr << "[FATAL] invalid PV score\n"; std::exit(1); }
            if (root && list[i].flip.pos == tt.moves[0] && pv_scored_tt_first(search,depth,end,true,tt.moves[0])) score = std::numeric_limits<double>::max();
            scores.emplace_back(score,i);
        }
        std::sort(scores.begin(),scores.end());
        int rank = 0; double prev = -std::numeric_limits<double>::infinity();
        for (const auto &[value,i] : scores) { if (value != prev) ++rank; prev = value; list[i].value = rank; }
#endif
    }
};
#endif
