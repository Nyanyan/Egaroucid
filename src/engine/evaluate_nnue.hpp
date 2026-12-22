/*
    Egaroucid Project

    @file evaluate_nnue.hpp
        NNUE model loading and search evaluation for SIMD and Generic.
    @license GPL-3.0-or-later
*/

#pragma once
#include <climits>
#include "nnue_lazy_stats.hpp"
#include "nnue/nnue_eval.hpp"
#ifdef EGAROUCID_NNUE_MPC_UNCERTAINTY
#include "nnue/nnue_uncertainty_table.hpp"
#endif
#ifdef EGAROUCID_NNUE_MPC_DUAL
#ifdef EGAROUCID_NNUE_MPC_DUAL_HEADER  // the coefficients of another head (e.g. "nnue/nnue_mpc_dual_head_p12.hpp")
#include EGAROUCID_NNUE_MPC_DUAL_HEADER
#else
#include "nnue/nnue_mpc_dual_head.hpp"
#endif
#ifndef EGAROUCID_NNUE_UHEAD_FILENAME
#define EGAROUCID_NNUE_UHEAD_FILENAME "nnue_mpc.egnh"  // the head nnue_mpc_dual_head.hpp was fitted for
#endif
#endif

inline bool initialize_nnue_models(const char *file, bool show_log) {
    if (!nnue::init(nnue::default_path(file), show_log)) return false;
#ifdef EGAROUCID_NNUE_HAS_LARGE
    const std::string large_file = nnue::default_path(file, EGAROUCID_NNUE_LARGE_FILENAME, "EGAROUCID_NNUE_LARGE_FILE");
    const char *large_error = nullptr;
    if (!nnue::init_weights(nnue::weights_large, large_file, show_log)) {
        large_error = "could not load weights";
    } else if (
        nnue::weights_large.mode != nnue::MODE_RESIDUAL || !nnue::weights_large.ft8 || nnue::weights_large.input_squares ||
        nnue::weights.mode != nnue::MODE_RESIDUAL) {
        large_error = "requires an int8 residual pattern network and a residual main network";
    }
#if defined(EGAROUCID_NNUE_LARGE_PV) || defined(EGAROUCID_NNUE_LARGE_PV_NEAR) || defined(EGAROUCID_NNUE_LARGE_NWS)
    else if (nnue::weights_large.W != 512 || nnue::weights_large.H != 32) {
        large_error = "expected a W512/H32 network";
    }
#endif
    if (large_error) {
        std::cerr << "[ERROR] [FATAL] " << EGAROUCID_NNUE_LARGE_FILENAME << " at \"" << large_file << "\": " << large_error
                  << ". Set EGAROUCID_NNUE_LARGE_FILE to the weights path, or rebuild with EGAROUCID_NNUE_NO_LARGE"
                  << " and remove any explicit large-network policy flags." << std::endl;
        return false;
    }
#endif
#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
    // the rows arrive in feature-lane order: only the int8 first layer sums them exactly in any order
    if (nnue::weights.mode != nnue::MODE_LINEAR && !nnue::weights.input_squares && !nnue::weights.ft8) {
        std::cerr << "[ERROR] [FATAL] EGAROUCID_EVAL_NNUE_PATTERNS needs an NNUE with an int8 first layer" << std::endl;
        return false;
    }
#endif
#ifdef EGAROUCID_NNUE_MPC_UNCERTAINTY
    if (!nnue::init_weights(nnue::uncertainty_weights, nnue::default_path(file, EGAROUCID_NNUE_UNCERTAINTY_FILENAME, "EGAROUCID_NNUE_UNCERTAINTY_FILE"), show_log)) {
        std::cerr << "[ERROR] [FATAL] NNUE uncertainty network not loaded" << std::endl;
        return false;
    }
#ifdef EGAROUCID_EVAL_NNUE_PATTERNS
    if (!nnue::uncertainty_weights.ft8) {
        std::cerr << "[ERROR] [FATAL] EGAROUCID_EVAL_NNUE_PATTERNS needs an uncertainty network with an int8 first layer" << std::endl;
        return false;
    }
#endif
#endif
#ifdef EGAROUCID_NNUE_MPC_DUAL
    if (!nnue::init_uhead(nnue::default_path(file, EGAROUCID_NNUE_UHEAD_FILENAME, "EGAROUCID_NNUE_UHEAD_FILE"),
                          nnue::default_path(file), nnue_mpc_net::UHEAD_HASH, show_log)) {
        std::cerr << "[ERROR] [FATAL] NNUE uncertainty head not loaded" << std::endl;
        return false;
    }
#endif
    return true;
}

#ifndef EGAROUCID_NNUE_OWN_LANES
inline void nnue_rows_of_search(Search *search, int *idx) {
#if USE_SIMD_EVALUATION
    nnue_rows_of_features(&search->eval.features[search->eval.feature_idx], idx);
#else
    nnue::compute_indices(search->board.player, search->board.opponent, idx);
#endif
}
#endif

#ifdef EGAROUCID_NNUE_CALL_SAMPLE
// Diagnostic build only: every EGAROUCID_NNUE_CALL_SAMPLE-th network run of each thread appends the board, the
// pattern value and the network value to the file named by the environment variable EGAROUCID_NNUE_CALL_SAMPLE_FILE
// (the positions where the search uses the network, compared with the training positions). A new file is written
// for each run. Only the residual pattern-input network at scope 1 is sampled: other configurations stop the engine.
// The root empties are one global for all searches: a probe that runs before the next root search, or two searches
// at once, can record another search's root.
#if defined(EGAROUCID_NNUE_SCOPE) && EGAROUCID_NNUE_SCOPE >= 2
#error "EGAROUCID_NNUE_CALL_SAMPLE samples only EGAROUCID_NNUE_SCOPE=1 (other scopes run the network in other functions)"
#endif
struct Nnue_call_sample {
    uint64_t player;
    uint64_t opponent;
    int32_t raw_pattern;    // pattern evaluation before rounding (1 disc = STEP)
    int16_t value;          // network value (search score units)
    uint8_t root_empties;   // empties of the root of the search that made the call
    uint8_t kind;           // 0: mid_evaluate_nnue, 1: mid_evaluate_nnue_and_u
};
static_assert(sizeof(Nnue_call_sample) == 24);
inline std::atomic<int> nnue_call_sample_root_empties{0};
#ifdef EGAROUCID_NNUE_CALL_SAMPLE_ROOT_ID
// Upper 32 bits identify the solve input. Low 8 bits hold its root empties.
inline std::atomic<uint64_t> nnue_call_sample_root_tag{0};
#endif
inline void nnue_call_sample(const Search *search, int raw, int value, int kind) {
    PV_DIAGNOSTIC_READ_ONLY();
    thread_local uint64_t count = 0;
    if (++count % EGAROUCID_NNUE_CALL_SAMPLE != 0) return;
    static std::mutex mtx;
    static FILE *file = nullptr;
    #ifdef EGAROUCID_NNUE_CALL_SAMPLE_ROOT_ID
        const uint64_t root_tag = nnue_call_sample_root_tag.load(std::memory_order_relaxed);
        const uint32_t root_id = static_cast<uint32_t>(root_tag >> 32);
        const uint8_t root_empties = static_cast<uint8_t>(root_tag);
    #else
        const uint8_t root_empties = static_cast<uint8_t>(nnue_call_sample_root_empties.load(std::memory_order_relaxed));
    #endif
    const Nnue_call_sample s{search->board.player, search->board.opponent, raw, (int16_t)value,
                             root_empties, (uint8_t)kind};
    std::lock_guard lock(mtx);
    if (!file) {
        if (nnue::weights.mode != nnue::MODE_RESIDUAL || nnue::weights.input_squares) {
            std::cerr << "[FATAL] EGAROUCID_NNUE_CALL_SAMPLE samples only the residual pattern-input network" << std::endl;
            std::exit(1);
        }
        const char *path = std::getenv("EGAROUCID_NNUE_CALL_SAMPLE_FILE");
        if (!path || !(file = std::fopen(path, "wb"))) {
            std::cerr << "[FATAL] EGAROUCID_NNUE_CALL_SAMPLE_FILE is not set or cannot be opened" << std::endl;
            std::exit(1);
        }
    }
    if (std::fwrite(&s, sizeof(s), 1, file) != 1
        #ifdef EGAROUCID_NNUE_CALL_SAMPLE_ROOT_ID
            || std::fwrite(&root_id, sizeof(root_id), 1, file) != 1
        #endif
    ) {
        std::cerr << "[FATAL] EGAROUCID_NNUE_CALL_SAMPLE_FILE write failed" << std::endl;
        std::exit(1);
    }
}
#endif

// the rounding of mid_evaluate_diff
template<int Scale = 1>
inline int mid_evaluate_round(int res) {
    res = round_pattern_score<Scale>(res);
    return std::clamp(res, -SCORE_MAX * Scale, SCORE_MAX * Scale);
}

// raw_pattern: mid_evaluate_raw of this node when the caller has it (residual model), INT_MIN otherwise
template<int Scale = 1>
inline int mid_evaluate_nnue(Search *search, int raw_pattern = INT_MIN, Nnue_lazy_site site = Nnue_lazy_site::other_leaf) {
    nnue_lazy_count(site);
    int raw = 0;
    if (nnue::weights.mode == nnue::MODE_RESIDUAL) {
        raw = raw_pattern != INT_MIN ? raw_pattern : mid_evaluate_raw(search);
    }
#if USE_SIMD
    if (nnue::weights.input_squares) {
        // square input: straight from the bitboards (no pattern indices)
        return nnue::score_of_total<Scale>(nnue::evaluate_total_squares(search->board.player, search->board.opponent, HW2 - search->n_discs, raw));
    }
#endif
#ifndef EGAROUCID_NNUE_OWN_LANES
    alignas(32) int idx[NNUE_N_INSTANCES];
    nnue_rows_of_search(search, idx);
    const int64_t total = nnue::evaluate_total_idx(idx, search->board.player, HW2 - search->n_discs, raw);
#ifdef EGAROUCID_NNUE_VERIFY
    if (total != nnue::evaluate_total(search->board.player, search->board.opponent, HW2 - search->n_discs, raw)) {
        std::cerr << "[ERROR] NNUE value from the feature lanes differs from the board" << std::endl;
        std::abort();
    }
#endif
#ifdef EGAROUCID_NNUE_CALL_SAMPLE
    nnue_call_sample(search, raw, nnue::score_of_total<Scale>(total), 0);
#endif
    return nnue::score_of_total<Scale>(total);
#else
    nnue_ensure_lanes(&search->eval);
    nnue::Lanes view;
    nnue::lanes_view(&search->eval.nnue_lanes[search->eval.feature_idx],
                     &search->eval.nnue_occ[search->eval.feature_idx],
                     nnue_other_side(&search->eval), &view);
#ifdef EGAROUCID_NNUE_VERIFY
    {
        nnue::Lanes ref;
        nnue::lanes_from_board(search->board.player, search->board.opponent, &ref);
        if (std::memcmp(&ref, &view, sizeof(ref)) != 0) {
            std::cerr << "[ERROR] NNUE incremental indices differ from the board" << std::endl;
            std::abort();
        }
    }
#endif
    const int64_t total = nnue::evaluate_total_lanes(&view, search->board.player, HW2 - search->n_discs, raw);
#ifdef EGAROUCID_NNUE_CALL_SAMPLE
    nnue_call_sample(search, raw, nnue::score_of_total<Scale>(total), 0);
#endif
    return nnue::score_of_total<Scale>(total);
#endif
}

#ifdef EGAROUCID_NNUE_HAS_LARGE
#ifdef EGAROUCID_NNUE_OWN_LANES
#error "Large NNUE leaves need the shared pattern rows (EGAROUCID_NNUE_REUSE16)"
#endif
// the large network's value (pattern value + its correction); raw_pattern: mid_evaluate_raw of this node
template<int Scale = 1>
inline int mid_evaluate_nnue_large(Search *search, int raw_pattern) {
    nnue_lazy_count(Nnue_lazy_site::other_leaf);
    alignas(32) int idx[NNUE_N_INSTANCES];
    nnue_rows_of_search(search, idx);
    const int64_t total = nnue::evaluate_total_idx(idx, search->board.player, HW2 - search->n_discs, raw_pattern, nnue::weights_large);
    return nnue::score_of_total<Scale>(total);
}
#endif

#ifdef EGAROUCID_NNUE_MPC_UNCERTAINTY
// learned uncertainty of the position (log sigma^2 of the outcome residual) minus its mean for the disc count
inline double nnue_uncertainty_dev(Search *search) {
    nnue_lazy_count(Nnue_lazy_site::u);
#ifndef EGAROUCID_NNUE_OWN_LANES
    alignas(32) int idx[NNUE_N_INSTANCES];
    nnue_rows_of_search(search, idx);
    const int64_t total = nnue::evaluate_total_idx(idx, search->board.player, HW2 - search->n_discs, 0, nnue::uncertainty_weights);
#else
    nnue_ensure_lanes(&search->eval);
    nnue::Lanes view;
    nnue::lanes_view(&search->eval.nnue_lanes[search->eval.feature_idx],
                     &search->eval.nnue_occ[search->eval.feature_idx],
                     nnue_other_side(&search->eval), &view);
    const int64_t total = nnue::evaluate_total_lanes(&view, search->board.player, HW2 - search->n_discs, 0, nnue::uncertainty_weights);
#endif
    return total / 8192.0 - nnue_uncertainty::MEAN_U[search->n_discs];
}

// the same network output without the disc-count mean (the MPC error network's input u)
inline double nnue_uncertainty_raw(Search *search) {
    return nnue_uncertainty_dev(search) + nnue_uncertainty::MEAN_U[search->n_discs];
}
#endif

#ifdef EGAROUCID_NNUE_MPC_DUAL
// NNUE value of the node and the uncertainty head's u (dual network) from one first-layer pass;
// raw_pattern as in mid_evaluate_nnue; u is the disc-count mean if the head cannot run
template<int Scale = 1>
inline int mid_evaluate_nnue_and_u(Search *search, int raw_pattern, double *u) {
    nnue_lazy_count(Nnue_lazy_site::u);
    const int raw = raw_pattern != INT_MIN ? raw_pattern : mid_evaluate_raw(search);
    int64_t total;
#ifndef EGAROUCID_NNUE_OWN_LANES
    alignas(32) int idx[NNUE_N_INSTANCES];
    nnue_rows_of_search(search, idx);
    if (!nnue::evaluate_total_and_u_idx(idx, search->board.player, HW2 - search->n_discs, raw, &total, u)) {
        *u = nnue_mpc_net::MEAN_U[search->n_discs];
    }
#else
    nnue_ensure_lanes(&search->eval);
    nnue::Lanes view;
    nnue::lanes_view(&search->eval.nnue_lanes[search->eval.feature_idx],
                     &search->eval.nnue_occ[search->eval.feature_idx],
                     nnue_other_side(&search->eval), &view);
    if (!nnue::evaluate_total_and_u_lanes(&view, search->board.player, HW2 - search->n_discs, raw, &total, u)) {
        *u = nnue_mpc_net::MEAN_U[search->n_discs];
    }
#endif
#ifdef EGAROUCID_NNUE_CALL_SAMPLE
    nnue_call_sample(search, raw, nnue::score_of_total<Scale>(total), 1);
#endif
    return nnue::score_of_total<Scale>(total);
}
#endif
