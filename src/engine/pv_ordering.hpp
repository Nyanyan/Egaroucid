// PV-only ordering; included after the historical move-list evaluators.
#pragma once

int nega_scout_node(Search *, int, int, int, bool, uint64_t, bool, Search_node_type, bool *);

inline int pv_ordering_depth(const Search *search, int canput, int depth, bool end, int mode = 0) {
    int d = end ? depth / 16 : depth / 8;
    if (use_root_move_ordering_extension(search, canput, end)) d = std::max(d, depth / 4);
    if (depth >= 25 && search->mpc_level < MPC_100_LEVEL) d = ((depth / 3) & ~1) + (depth & 1);
    if (!mode) return d; // current static/TT ordering depth
    if (end) d = std::clamp((depth - 15) / 3 + (depth >= 27), 1, 6) + EGAROUCID_PV_MO_SHALLOW_END_ADD;
    else if (mode == 2) d = depth / 4;
    else if (mode == 3) d = depth / 3;
    return std::clamp(d, 0, EGAROUCID_PV_MO_SHALLOW_MAX);
}

inline bool pv_ordering_demote_tt(int depth, Tt_move_kind kind, bool pv = true) {
#if EGAROUCID_PV_MO_TT_KIND
    return pv && depth >= EGAROUCID_PV_MO_MIN_DEPTH && kind == Tt_move_kind::UNVERIFIED;
#else
    return false;
#endif
}

#if EGAROUCID_PV_MO_SHALLOW || defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
// Saves MPC and auxiliary-evaluation state, without reconfiguring root policy
// or PV extension. The non-PV node type prevents extensions in this probe.
inline int pv_shallow_value(Search *search, int alpha, int beta, int depth,
                            bool end, uint_fast8_t mpc, uint64_t legal, bool *searching) {
    const auto saved_mpc = search->mpc_level;
    Pv_auxiliary_scope auxiliary;
    search->mpc_level = mpc;
    int value;
    {
        Move_ordering_eval_scope scope(*search, depth, end);
        value = nega_scout_node(search, alpha, beta, depth, false, legal, false, SEARCH_NODE_NONPV, searching);
    }
    search->mpc_level = saved_mpc;
    return value;
}
#endif

inline bool move_list_evaluate_pv(Search *search, Flip_value *list, int n, uint_fast8_t *moves,
    Tt_move_kind kind, int depth, int alpha, int beta, bool end, bool *searching, bool pv = true) {
#ifdef EGAROUCID_PV_MO_ENABLED
    if (pv && depth >= EGAROUCID_PV_MO_MIN_DEPTH && n > 1) {
        const int d = pv_ordering_depth(search, n, depth, end, EGAROUCID_PV_MO_SHALLOW);
        const int a = -std::min(SEARCH_SCORE_MAX, beta + MOVE_ORDERING_VALUE_OFFSET_BETA);
        const int b = -std::max(-SEARCH_SCORE_MAX, alpha - MOVE_ORDERING_VALUE_OFFSET_ALPHA);
        const int weight = W_VALUE + d * W_VALUE_DEEP_ADDITIONAL;
        for (int i = 0; i < n; ++i) {
            auto &c = list[i];
            if (!c.flip.flip) continue;
            const bool demoted = c.flip.pos == moves[0] && pv_ordering_demote_tt(depth, kind);
            if (c.flip.pos == moves[0] && !demoted) { c.value = W_1ST_MOVE; continue; }
            if (c.flip.pos == moves[1] && EGAROUCID_PV_MO_TT_KIND < 2) { c.value = W_2ND_MOVE; continue; }
            c.value = 0;
#if USE_KILLER_MOVE_MO
            if (!end) {
                c.value += search->get_killer_bonus(c.flip.pos) * W_KILLER;
                const int previous = search->get_prev_move();
                c.value += search->get_history_bonus(previous, c.flip.pos) * W_HISTORY_MOVE;
                c.value += search->get_counter_move_bonus(previous, c.flip.pos) * W_COUNTER_MOVE;
            }
#endif
            search->move(&c.flip);
            c.n_legal = search->board.get_legal();
            c.value += (MO_OFFSET_L_PM - get_weighted_n_moves(c.n_legal)) * W_MOBILITY;
            if (d >= 1) c.value += (MO_OFFSET_L_PM - get_potential_mobility(search->board.opponent,
                ~(search->board.player | search->board.opponent))) * W_POTENTIAL_MOBILITY;
            int value = SEARCH_SCORE_UNDEFINED, cost = 0, estimate = SEARCH_SCORE_UNDEFINED;
            const bool accepted = d >= MOVE_ORDERING_TT_REUSE_MIN_DEPTH &&
                get_move_ordering_tt_value(search, search->board.hash(), d, a, b, &value);
            bool estimated = false;
#if defined(EGAROUCID_PV_MO_TT_BOUNDS) || defined(EGAROUCID_PV_MO_COST_ENABLED)
            estimated = transposition_table.get_ordering_bound_estimate(search, search->board.hash(), d, &estimate, &cost);
#endif
            if (accepted) c.value += W_TT_BONUS;
            else {
#ifdef EGAROUCID_PV_MO_TT_BOUNDS
                if (estimated) value = estimate;
                else
#endif
                {
#if EGAROUCID_PV_MO_SHALLOW
                    value = pv_shallow_value(search, a, b, d, end, EGAROUCID_PV_MO_SHALLOW_MPC, c.n_legal, searching);
#elif defined(EGAROUCID_PV_MO_NNUE)
                    value = mid_evaluate_nnue<SEARCH_SCORE_SCALE>(search);
                    if (!end) c.static_eval = value; // same ordinary-leaf hint as R4
#else
                    value = move_ordering_mid_evaluate(search, &c, !end);
#endif
                }
            }
            // Undefined means cancellation: never turn it into an ordering value.
            if (value == SEARCH_SCORE_UNDEFINED) { search->undo(&c.flip); return false; }
            c.value += (SEARCH_SCORE_MAX - value) * weight / SEARCH_SCORE_SCALE;
            // All bonuses are discs of the value term. One bonus disc adds
            // weight points; cost W adds W discs per stored node-count bit.
            if (demoted) c.value += int(EGAROUCID_PV_MO_UNVERIFIED_BONUS * weight);
            if (c.flip.pos == moves[1] && EGAROUCID_PV_MO_TT_KIND >= 2)
                c.value += int(EGAROUCID_PV_MO_SECOND_BONUS * weight);
            c.value += int(EGAROUCID_PV_MO_TT_COST_W * cost * weight);
#ifdef EGAROUCID_MO_METADATA
            c.mo_value = value; c.mo_weight = weight; c.mo_tt_value = accepted;
#endif
            search->undo(&c.flip);
        }
        return false;
    }
#endif
    return move_list_evaluate(search, list, n, moves, depth, alpha, beta, end, searching
#ifdef EGAROUCID_MO_TRACK_PV_NODE
        , pv
#endif
    );
}
