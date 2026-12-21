/*
    Egaroucid Project

    Optional .egev2 evaluation for move ordering and shallow auxiliary
    ordering/MPC searches. Features are shared with the main evaluation.
    Auxiliary results may use the ordinary TT without a model tag, or skip
    TT bounds for comparison; normal main-search leaves retain their model.
*/

#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <vector>
#include "large_pages.hpp"
#include "move_ordering_policy.hpp"
#include "nnue_lazy_stats.hpp"

inline int eval_move_ordering_mid_shallow_max_depth = 0;
inline bool eval_move_ordering_mid_shallow_share_tt = false;
inline bool eval_move_ordering_mid_shallow_end_only = false;

#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
inline bool eval_move_ordering_mid_enabled = false;
inline Eval_table_vector eval_move_ordering_mid_patterns;
inline int16_t eval_move_ordering_mid_num[N_PHASES][MAX_STONE_NUM];
inline bool eval_move_ordering_aux_enabled = false;
inline Eval_table_vector eval_move_ordering_aux_patterns;
inline int16_t eval_move_ordering_aux_num[N_PHASES][MAX_STONE_NUM];
#if !USE_SIMD_EVALUATION
inline const int16_t *eval_move_ordering_mid_tables[2][N_PHASES][N_PATTERNS];
inline const int16_t *eval_move_ordering_aux_tables[2][N_PHASES][N_PATTERNS];
#endif

// Validate the compressed and decoded lengths before publishing any table.
// In particular, .egev2 has no feature-definition metadata of its own.
inline bool load_eval_move_ordering_model_file(const char *file, bool show_log, bool auxiliary) {
    auto &model_patterns = auxiliary ? eval_move_ordering_aux_patterns : eval_move_ordering_mid_patterns;
    auto &model_num = auxiliary ? eval_move_ordering_aux_num : eval_move_ordering_mid_num;
#if !USE_SIMD_EVALUATION
    auto &model_tables = auxiliary ? eval_move_ordering_aux_tables : eval_move_ordering_mid_tables;
#endif
    Eval_load_log progress(show_log, auxiliary ? "auxiliary move ordering evaluation file " :
        "static move ordering evaluation file ", file);
    std::ifstream input(file, std::ios::binary | std::ios::ate);
    if (!input) {
        std::cerr << "[ERROR] can't open move ordering evaluation " << file << std::endl;
        return false;
    }
    const std::streamoff file_size = input.tellg();
    input.seekg(0);
    int32_t compressed_size = 0;
    input.read(reinterpret_cast<char *>(&compressed_size), sizeof(compressed_size));
    const size_t expected_size = size_t(N_PHASES) * (N_PATTERN_PARAMS_RAW + MAX_STONE_NUM);
    if (!input || compressed_size <= 0 || size_t(compressed_size) > expected_size ||
        file_size != std::streamoff(sizeof(compressed_size)) + std::streamoff(compressed_size) * 2) {
        std::cerr << "[ERROR] invalid move ordering evaluation length" << std::endl;
        return false;
    }
    std::vector<int16_t> compressed(compressed_size);
    input.read(reinterpret_cast<char *>(compressed.data()), compressed.size() * sizeof(int16_t));
    if (!input) {
        return false;
    }
    progress.update(10);
    std::vector<int16_t> parameters;
    parameters.reserve(expected_size);
    for (size_t i = 0; i < compressed.size(); ++i) {
        const int16_t value = compressed[i];
        const size_t count = value >= N_ZEROS_PLUS ? value - N_ZEROS_PLUS : 1;
        if (count == 0 || count > expected_size - parameters.size()) {
            std::cerr << "[ERROR] invalid move ordering evaluation parameter count" << std::endl;
            return false;
        }
        parameters.insert(parameters.end(), count, value >= N_ZEROS_PLUS ? 0 : value);
        // Sample every 256K entries to avoid a division for each parameter.
        if ((i + 1) % (1 << 18) == 0) {
            progress.update(10 + static_cast<int>(50 * (i + 1) / compressed.size()));
        }
    }
    if (parameters.size() != expected_size) {
        std::cerr << "[ERROR] move ordering evaluation has " << parameters.size()
                  << " parameters; expected " << expected_size << std::endl;
        return false;
    }
    size_t source_offset = 0;
    for (int phase = 0; phase < N_PHASES; ++phase) {
        for (int i = 0; i < N_PATTERN_PARAMS_RAW; ++i) {
            if (parameters[source_offset + i] < -4092 || parameters[source_offset + i] > 4092) {
                std::cerr << "[ERROR] move ordering pattern value outside [-4092, 4092]" << std::endl;
                return false;
            }
        }
        source_offset += N_PATTERN_PARAMS_RAW + MAX_STONE_NUM;
        progress.update(60 + 10 * (phase + 1) / N_PHASES);
    }
#if USE_SIMD_EVALUATION
    Eval_table_vector patterns(size_t(N_PHASES) * N_PATTERN_PARAMS, 0);
#else
    // Compact tables for both player orientations, without padding patterns
    // to MAX_EVALUATE_IDX. Main evaluation and FM Dim0 tables are untouched.
    Eval_table_vector patterns(size_t(2) * N_PHASES * N_PATTERN_PARAMS_RAW);
#endif
    source_offset = 0;
    for (int phase = 0; phase < N_PHASES; ++phase) {
#if USE_SIMD_EVALUATION
        int16_t *destination = patterns.data() + size_t(phase) * N_PATTERN_PARAMS;
        for (int i = 0; i < N_PATTERN_PARAMS_RAW; ++i) {
            destination[i + 1] = parameters[source_offset + i] + SIMD_EVAL_MAX_VALUE;
        }
#else
        size_t pattern_offset = 0;
        for (int pattern = 0; pattern < N_PATTERNS; ++pattern) {
            const int count = pow3[pattern_sizes[pattern]];
            int16_t *normal = patterns.data() + size_t(phase) * N_PATTERN_PARAMS_RAW + pattern_offset;
            int16_t *reversed = normal + size_t(N_PHASES) * N_PATTERN_PARAMS_RAW;
            for (int i = 0; i < count; ++i) {
                normal[i] = parameters[source_offset + pattern_offset + i];
                reversed[swap_player_idx(i, pattern_sizes[pattern])] = normal[i];
            }
            pattern_offset += count;
        }
#endif
        source_offset += N_PATTERN_PARAMS_RAW;
        std::copy_n(parameters.data() + source_offset, MAX_STONE_NUM, model_num[phase]);
        source_offset += MAX_STONE_NUM;
        progress.update(70 + 20 * (phase + 1) / N_PHASES);
    }
#if USE_SIMD_EVALUATION
    for (int phase = 0; phase < N_PHASES; ++phase) {
        permute_eval_table(patterns.data() + size_t(phase) * N_PATTERN_PARAMS);
        progress.update(90 + 10 * (phase + 1) / N_PHASES);
    }
#endif
    model_patterns.swap(patterns);
#if !USE_SIMD_EVALUATION
    for (int orientation = 0; orientation < 2; ++orientation) {
        for (int phase = 0; phase < N_PHASES; ++phase) {
            size_t offset = size_t(orientation * N_PHASES + phase) * N_PATTERN_PARAMS_RAW;
            for (int pattern = 0; pattern < N_PATTERNS; ++pattern) {
                model_tables[orientation][phase][pattern] = model_patterns.data() + offset;
                offset += pow3[pattern_sizes[pattern]];
            }
        }
    }
#endif
    (auxiliary ? eval_move_ordering_aux_enabled : eval_move_ordering_mid_enabled) = true;
    progress.update(100);
    return true;
}

inline bool load_eval_move_ordering_mid_file(const char *file, bool show_log) {
    // Explicit model selection keeps the experimental/manual CLI semantics.
    eval_move_ordering_auto_enabled = false;
    return load_eval_move_ordering_model_file(file, show_log, false);
}

inline bool load_eval_move_ordering_aux_file(const char *file, bool show_log) {
    return load_eval_move_ordering_model_file(file, show_log, true);
}

template<int Scale = 1>
inline int mid_evaluate_separate_move_ordering(Search *search, bool auxiliary = false) {
    const bool use_auxiliary = auxiliary && eval_move_ordering_aux_enabled;
    const auto &model_num = use_auxiliary ? eval_move_ordering_aux_num : eval_move_ordering_mid_num;
    const int phase = search->phase();
#if USE_SIMD_EVALUATION
    const auto &model_patterns = use_auxiliary ? eval_move_ordering_aux_patterns : eval_move_ordering_mid_patterns;
    const int16_t *table = model_patterns.data() + size_t(phase) * N_PATTERN_PARAMS;
    int result = calc_pattern_table(table, &search->eval.features[search->eval.feature_idx]);
#else
    const int orientation = search->eval.reversed[search->eval.feature_idx];
    const auto &model_tables = use_auxiliary ? eval_move_ordering_aux_tables : eval_move_ordering_mid_tables;
    int result = 0;
    for (int i = 0; i < N_PATTERN_FEATURES; ++i) {
        result += model_tables[orientation][phase][feature_to_pattern[i]][search->eval.features[search->eval.feature_idx][i]];
    }
#endif
    result += model_num[phase][pop_count_ull(search->board.player)];
#if USE_SIMD_EVALUATION
    result = round_pattern_score<Scale>(result);
#else
    result += result >= 0 ? (STEP / Scale / 2) : -(STEP / Scale / 2);
    result /= STEP / Scale;
#endif
    return std::clamp(result, -SCORE_MAX * Scale, SCORE_MAX * Scale);
}
#else
inline constexpr bool eval_move_ordering_mid_enabled = false;
inline constexpr bool eval_move_ordering_aux_enabled = false;
inline bool load_eval_move_ordering_mid_file(const char *, bool) {
    std::cerr << "[ERROR] separate .egev2 move ordering evaluation is unavailable in this build" << std::endl;
    return false;
}
inline bool load_eval_move_ordering_aux_file(const char *, bool) {
    std::cerr << "[ERROR] separate auxiliary evaluation is unavailable in this build" << std::endl;
    return false;
}
#endif

inline bool initialize_auto_move_ordering_models(const char *main_eval_file, bool show_log) {
    eval_move_ordering_auto_enabled = false;
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
    eval_move_ordering_mid_enabled = false;
    eval_move_ordering_aux_enabled = false;
    if (!eval_move_ordering_auto_requested) return true;
    const std::string main_path(main_eval_file);
    const auto separator = main_path.find_last_of("/\\");
    const std::string directory = separator == std::string::npos ? "" : main_path.substr(0, separator + 1);
    const std::string offset_file = directory + "offset0_16.egev2";
    const std::string decay_file = directory + "decay_half16.egev2";
    if (!load_eval_move_ordering_model_file(offset_file.c_str(), show_log, false) ||
        !load_eval_move_ordering_model_file(decay_file.c_str(), show_log, true)) {
        eval_move_ordering_mid_enabled = false;
        eval_move_ordering_aux_enabled = false;
        std::cerr << "[ERROR] [FATAL] automatic move ordering models not loaded" << std::endl;
        return false;
    }
    eval_move_ordering_auto_enabled = true;
    if (show_log) std::cerr << "automatic move ordering policy initialized (midgame >=27, endgame >74%)" << std::endl;
#else
    (void)main_eval_file;
    (void)show_log;
#endif
    return true;
}

inline Move_ordering_model search_static_ordering_model(const Search *search) {
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
    if (search->move_ordering_policy.automatic) return search->move_ordering_policy.static_model;
    if (!eval_move_ordering_auto_enabled && eval_move_ordering_mid_enabled) return Move_ordering_model::primary;
#endif
    return Move_ordering_model::ordinary;
}

inline bool search_uses_separate_ordering_evaluation(const Search *search) {
    return search_static_ordering_model(search) != Move_ordering_model::ordinary;
}

inline int mid_evaluate_for_ordering(Search *search) {
#if EGAROUCID_PV_MO_SHALLOW || defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
    // A PV ordering probe can run past the last empty. Pattern phases cover
    // 4..63 discs only; a full board has a terminal value, not a static value.
    if (pv_auxiliary_active && search->n_discs == HW2) return search_score_from_disc(end_evaluate(&search->board));
#endif
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
    const auto model = search_static_ordering_model(search);
    if (model != Move_ordering_model::ordinary) {
        return mid_evaluate_separate_move_ordering<SEARCH_SCORE_SCALE>(search, model == Move_ordering_model::secondary);
    }
#endif
#if USE_DIM0_ONLY_EVALUATION
    return mid_evaluate_diff<SEARCH_SCORE_SCALE>(search);
#else
    return mid_evaluate_move_ordering_dim0<SEARCH_SCORE_SCALE>(search);
#endif
}

// Only callers performing an auxiliary ordering/MPC search enter this scope.
// Depth is tested once at its entry; reaching depth <= 5 in the main search
// never enables it. Passes and nested MPC probes retain the selected model.
class Move_ordering_eval_scope {
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
    Search &search;
    const bool saved_evaluation;
    const bool saved_tt;
    const bool saved_parallel;
    const Move_ordering_model saved_model;
#endif
public:
    Move_ordering_eval_scope(Search &s, int depth, bool is_end_search = false)
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
        : search(s), saved_evaluation(s.use_separate_shallow_evaluation),
          saved_tt(s.share_separate_shallow_eval_tt), saved_parallel(s.use_multi_thread),
          saved_model(s.separate_shallow_model)
#endif
    {
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
        const auto &policy = search.move_ordering_policy;
        const int max_depth = policy.automatic ? policy.auxiliary_max_depth : eval_move_ordering_mid_shallow_max_depth;
        const bool end_only = policy.automatic || eval_move_ordering_mid_shallow_end_only;
        const bool permitted_context = !end_only || is_end_search || saved_evaluation;
        const auto model = policy.automatic ? policy.auxiliary_model
            : (eval_move_ordering_aux_enabled ? Move_ordering_model::secondary : Move_ordering_model::primary);
        // (experiment variant 3 keeps static ordering ordinary but still substitutes the auxiliary leaves)
        if ((search_uses_separate_ordering_evaluation(&search) || (EGAROUCID_MO_POLICY_VARIANT == 3 && policy.automatic)) &&
            model != Move_ordering_model::ordinary &&
            permitted_context && depth > 0 && depth <= max_depth) {
            search.use_separate_shallow_evaluation = true;
            search.separate_shallow_model = model;
            search.share_separate_shallow_eval_tt = policy.automatic ? policy.share_tt : eval_move_ordering_mid_shallow_share_tt;
            search.use_multi_thread = false;
        }
#else
        (void)s;
        (void)depth;
        (void)is_end_search;
#endif
    }
    Move_ordering_eval_scope(const Move_ordering_eval_scope &) = delete;
    Move_ordering_eval_scope &operator=(const Move_ordering_eval_scope &) = delete;
    ~Move_ordering_eval_scope() {
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
        search.use_separate_shallow_evaluation = saved_evaluation;
        search.share_separate_shallow_eval_tt = saved_tt;
        search.use_multi_thread = saved_parallel;
        search.separate_shallow_model = saved_model;
#endif
    }
};

inline bool search_uses_separate_shallow_evaluation(const Search *search) {
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
    return search->use_separate_shallow_evaluation;
#else
    (void)search;
    return false;
#endif
}

inline int mid_evaluate_for_search(Search *search, Nnue_lazy_site site = Nnue_lazy_site::other_leaf) {
#if EGAROUCID_PV_MO_SHALLOW || defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
    if (pv_auxiliary_active && search->n_discs == HW2) return search_score_from_disc(end_evaluate(&search->board));
#endif
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
    if (search->use_separate_shallow_evaluation) {
        return mid_evaluate_separate_move_ordering<SEARCH_SCORE_SCALE>(search, search->separate_shallow_model == Move_ordering_model::secondary);
    }
#endif
#if !USE_DIM0_ONLY_EVALUATION
    if (search->use_dim0_mpc_eval) {
        return mid_evaluate_dim0<SEARCH_SCORE_SCALE>(search);
    }
#endif
#ifdef EGAROUCID_NNUE
    return mid_evaluate_nnue<SEARCH_SCORE_SCALE>(search, INT_MIN, site);
#else
    return mid_evaluate_diff<SEARCH_SCORE_SCALE>(search);
#endif
}

#ifdef EGAROUCID_NNUE_HAS_LARGE
template<bool Pv>
inline bool use_large_leaf(int pattern_value, int alpha) {
#ifdef EGAROUCID_NNUE_LEAF_LARGE
    return std::abs(pattern_value - alpha) <= EGAROUCID_NNUE_LEAF_LARGE * SEARCH_SCORE_SCALE;
#else
#ifdef EGAROUCID_NNUE_LARGE_PV
    if constexpr (Pv) return true;
#elif defined(EGAROUCID_NNUE_LARGE_PV_NEAR)
    if constexpr (Pv) return std::abs(pattern_value - alpha) <= EGAROUCID_NNUE_LARGE_PV_NEAR * SEARCH_SCORE_SCALE;
#endif
#ifdef EGAROUCID_NNUE_LARGE_NWS
    return !Pv && std::abs(pattern_value - alpha) <= EGAROUCID_NNUE_LARGE_NWS * SEARCH_SCORE_SCALE;
#else
    return false;
#endif
#endif
}
#endif

// Pattern value and alpha use this node's perspective. Callers in the
// full-window search mark both depth-zero and depth-one child evaluations.
template<bool Pv = false>
inline int mid_evaluate_for_search_near(Search *search, int alpha, Nnue_lazy_site site = Nnue_lazy_site::other_leaf) {
#if defined(EGAROUCID_NNUE) && defined(EGAROUCID_NNUE_HAS_LARGE)
    bool main_network = true;
#if EGAROUCID_PV_MO_SHALLOW || defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
    if (pv_auxiliary_active && search->n_discs == HW2) main_network = false;
#endif
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
    if (search->use_separate_shallow_evaluation) main_network = false;
#endif
#if !USE_DIM0_ONLY_EVALUATION
    if (search->use_dim0_mpc_eval) main_network = false;
#endif
    if (main_network) {
        const int raw = mid_evaluate_raw(search);
        const int pattern_value = mid_evaluate_round<SEARCH_SCORE_SCALE>(raw);
        if (use_large_leaf<Pv>(pattern_value, alpha)) {
            return mid_evaluate_nnue_large<SEARCH_SCORE_SCALE>(search, raw);
        }
        return mid_evaluate_nnue<SEARCH_SCORE_SCALE>(search, raw, site);
    }
#else
    (void)alpha;
#endif
    return mid_evaluate_for_search(search, site);
}

// Leaf value seen from the parent of a null-window node (beta = alpha + 1). With
// EGAROUCID_NNUE_LAZY = C, the pattern evaluation stands in for the network whenever it lies more
// than C discs from alpha, so the network runs only near the window (not exact: the network may
// disagree with the pattern evaluation by more than C).
inline int mid_evaluate_for_search_nws_leaf(Search *search, int alpha) {
#if EGAROUCID_PV_MO_SHALLOW || defined(EGAROUCID_PV_STATS) || defined(EGAROUCID_PV_FEATURES) || defined(EGAROUCID_PV_MO_SCORED)
    if (pv_auxiliary_active && search->n_discs == HW2) return -search_score_from_disc(end_evaluate(&search->board));
#endif
#if defined(EGAROUCID_NNUE) && (defined(EGAROUCID_NNUE_LAZY) || defined(EGAROUCID_NNUE_LAZY_LEAF_ALWAYS) || defined(EGAROUCID_NNUE_LAZY_STATS) || defined(EGAROUCID_NNUE_LARGE_NWS))
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION
    if (search->use_separate_shallow_evaluation) {
        return -mid_evaluate_for_search(search, Nnue_lazy_site::nws_leaf);
    }
#endif
    const int raw = mid_evaluate_raw(search);
    const int pattern_value = -mid_evaluate_round<SEARCH_SCORE_SCALE>(raw);
#if defined(EGAROUCID_NNUE_LEAF_LARGE) || defined(EGAROUCID_NNUE_LARGE_NWS)
    if (use_large_leaf<false>(pattern_value, alpha)) {
        return -mid_evaluate_nnue_large<SEARCH_SCORE_SCALE>(search, raw);
    }
#endif
    bool skip = false;
#if defined(EGAROUCID_NNUE_LAZY) && !defined(EGAROUCID_NNUE_LAZY_LEAF_ALWAYS)
    skip = pattern_value > alpha + EGAROUCID_NNUE_LAZY * SEARCH_SCORE_SCALE || pattern_value < alpha - EGAROUCID_NNUE_LAZY * SEARCH_SCORE_SCALE;
#endif
    const int value = skip ? pattern_value : -mid_evaluate_nnue<SEARCH_SCORE_SCALE>(search, raw, Nnue_lazy_site::nws_leaf);
#ifdef EGAROUCID_NNUE_LAZY_STATS
    // The production result is fixed. The extra network result is counting-only.
    const int network = skip ? -mid_evaluate_nnue<SEARCH_SCORE_SCALE>(search, raw, Nnue_lazy_site::diagnostic) : value;
    nnue_lazy_hist(0, std::abs(pattern_value - alpha), (pattern_value > alpha) != (network > alpha));
#endif
    return value;
#else
    (void)alpha;
    return -mid_evaluate_for_search(search, Nnue_lazy_site::nws_leaf);
#endif
}

inline int move_ordering_leaf_hint(Search *search, int static_value) {
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
    if (search->separate_shallow_model == search_static_ordering_model(search)) return static_value;
#endif
    return mid_evaluate_for_search(search);
}
