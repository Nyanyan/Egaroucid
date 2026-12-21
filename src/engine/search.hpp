/*
    Egaroucid Project

    @file search.hpp
        Search common structure
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
    @notice I referred to codes written by others
*/

#pragma once
#include <iostream>
#include <fstream>
#include <algorithm>
#include <cassert>
#include "setting.hpp"
#include "move_ordering_policy.hpp"
#include "common.hpp"
#include "board.hpp"
#include "thread_pool.hpp"
#include "evaluate_common.hpp"
#include "evaluate.hpp"
#include "flip.hpp"
#include "ybwc_all_split_stats.hpp"

/*
    @brief Search switch parameters
*/
constexpr int END_FAST_DEPTH = 6;
constexpr int END_SIMPLE_DEPTH = 10;
constexpr int MID_TO_END_DEPTH = 13;
constexpr int MID_TO_END_DEPTH_MPC = 9;
constexpr int MID_SIMPLE_ORDERING_DEPTH = 4;

// A root search copies this thread-local setting into Search.  Parallel child
// searches then inherit it explicitly, because they may run on another worker.
inline thread_local int ybwc_mid_split_task_limit = YBWC_MID_MAX_SPLIT_TASKS;

class Scoped_ybwc_mid_split_task_limit {
    private:
        int previous_limit;

    public:
        explicit Scoped_ybwc_mid_split_task_limit(int task_limit)
            : previous_limit(ybwc_mid_split_task_limit) {
            ybwc_mid_split_task_limit = task_limit;
        }

        ~Scoped_ybwc_mid_split_task_limit() {
            ybwc_mid_split_task_limit = previous_limit;
        }
};




constexpr uint64_t TIME_LIMIT_INF = 18446744073709551615ULL;


/*
    @brief Search constant
*/
constexpr int SCORE_UNDEFINED = -126;
constexpr int MOVE_UNDEFINED = 125;
constexpr int MOVE_NOMOVE = 65;
constexpr int MOVE_PASS = 64;
constexpr int SEARCH_BOOK = -1;
constexpr int MAX_N_BRANCHES = 35;

/*
    Per-node information carried by midgame null-window search.

    The representation deliberately fits in the same four-byte argument slot
    as the old `bool skipped` parameter.  Construction is restricted so that
    a stale bool cannot silently become a cached static evaluation of 0.
*/
enum class Nws_expected_node : uint8_t { unknown, all, cut };

inline constexpr Nws_expected_node nws_child_prediction(Nws_expected_node parent, bool first) {
#if EGAROUCID_YBWC_PREDICT && EGAROUCID_YBWC_ALL_SPLIT_PARENT
    if (parent == Nws_expected_node::all) return Nws_expected_node::cut;
    if (parent == Nws_expected_node::cut && first) return Nws_expected_node::all;
#endif
    return Nws_expected_node::unknown;
}

class Nws_node_hint {
    private:
#if EGAROUCID_YBWC_PREDICT && EGAROUCID_YBWC_ALL_SPLIT_PARENT
        // Scores and sentinels fit in 16 bits even at score scale 4.
        int16_t value;
        Nws_expected_node expected = Nws_expected_node::unknown;
#else
        int value;
#endif

        explicit constexpr Nws_node_hint(const int value_) : value(value_) {}

    public:
        static constexpr Nws_node_hint after_pass() {
            return Nws_node_hint(SEARCH_SCORE_INF);
        }

        static constexpr Nws_node_hint no_static_eval() {
            return Nws_node_hint(SEARCH_SCORE_UNDEFINED);
        }

        static Nws_node_hint from_optional_static_eval(const int static_eval) {
            if (static_eval == SEARCH_SCORE_UNDEFINED) {
                return no_static_eval();
            }
#if defined(EGAROUCID_VALIDATE_NWS_STATIC_EVAL_REUSE)
            assert(-SEARCH_SCORE_MAX <= static_eval && static_eval <= SEARCH_SCORE_MAX);
#endif
            return Nws_node_hint(static_eval);
        }

        constexpr Nws_expected_node expected_node() const {
#if EGAROUCID_YBWC_PREDICT && EGAROUCID_YBWC_ALL_SPLIT_PARENT
            return expected;
#else
            return Nws_expected_node::unknown;
#endif
        }

        constexpr Nws_node_hint with_expected(Nws_expected_node type) const {
            Nws_node_hint result = *this;
#if EGAROUCID_YBWC_PREDICT && EGAROUCID_YBWC_ALL_SPLIT_PARENT
            result.expected = type;
#endif
            return result;
        }

#if EGAROUCID_ESC_SKIP
        // Endgame moves never cache a static evaluation. This tag follows the
        // move through sorting and split publication. It is NOT a pass.
        static constexpr int sc_checked = -SEARCH_SCORE_INF;
        static constexpr Nws_node_hint end_child(int tag) {
            return tag == sc_checked ? Nws_node_hint(sc_checked) : no_static_eval();
        }
        constexpr bool esc_done() const { return value == sc_checked; }
#endif

        constexpr bool is_after_pass() const {
            return value == SEARCH_SCORE_INF;
        }

        constexpr bool has_static_eval() const {
            return -SEARCH_SCORE_MAX <= value && value <= SEARCH_SCORE_MAX;
        }

        int get_static_eval() const {
#if defined(EGAROUCID_VALIDATE_NWS_STATIC_EVAL_REUSE)
            assert(has_static_eval());
#endif
            return value;
        }
};

static_assert(sizeof(Nws_node_hint) == sizeof(int));
#if EGAROUCID_YBWC_PREDICT && EGAROUCID_YBWC_ALL_SPLIT_PARENT
// Detached tasks must discard cached evaluations without discarding type.
static_assert(Nws_node_hint::no_static_eval().with_expected(Nws_expected_node::cut).expected_node() == Nws_expected_node::cut);
static_assert(!Nws_node_hint::no_static_eval().with_expected(Nws_expected_node::all).has_static_eval());
#endif

enum Search_node_type : uint_fast8_t {
    SEARCH_NODE_PV,
    SEARCH_NODE_NONPV
};

inline bool is_pv_node(const Search_node_type node_type) {
    return node_type == SEARCH_NODE_PV;
}

constexpr int PV_EXTENSION_DISABLED = -1;

/*
    Return the number of empty squares at which an Edax-style PV search is
    extended to the end of the game. Reaching the trigger with at least two
    nominal plies left is checked at the node, matching Edax's effective
    depth + 8/10/12/14 schedule.

    Reference:
    https://github.com/abulmo/edax-reversi/blob/713a434f13b3d15fb69c61b9ba3641aed82c496c/src/search.c
*/
constexpr int get_pv_extension_empties(const int depth, const int n_empties) {
    if (depth >= n_empties || depth <= 9) {
        return PV_EXTENSION_DISABLED;
    }
    if (depth <= 12) {
        return 10;
    }
    if (depth <= 18) {
        return 12;
    }
    if (depth <= 24) {
        return 14;
    }
    return 16;
}

constexpr bool should_extend_pv_to_end(
    const int depth,
    const int n_empties,
    const int pv_extension_empties,
    const bool is_end_search,
    const Search_node_type node_type
) {
    return USE_PV_EXTENSION &&
        !is_end_search &&
        is_pv_node(node_type) &&
        depth >= 2 &&
        depth < n_empties &&
        pv_extension_empties != PV_EXTENSION_DISABLED &&
        n_empties <= pv_extension_empties;
}

// PV extensions per thread_id. Lazy SMP workers, YBWC tasks and shared split
// workers search on their own Search copies, whose n_pv_extensions never reach
// the root search, but they all carry the root's thread_id.
inline std::atomic<uint64_t> pv_extension_counts[THREAD_ID_SIZE];

inline void count_pv_extension(const thread_id_t thread_id) {
    if (0 <= thread_id && thread_id < THREAD_ID_SIZE) {
        pv_extension_counts[thread_id].fetch_add(1, std::memory_order_relaxed);
    }
}

inline uint64_t get_pv_extension_count(const thread_id_t thread_id) {
    if (0 <= thread_id && thread_id < THREAD_ID_SIZE) {
        return pv_extension_counts[thread_id].load(std::memory_order_relaxed);
    }
    return 0;
}

inline Search_node_type search_child_node_type(const Search_node_type parent_node_type) {
    return is_pv_node(parent_node_type) ? SEARCH_NODE_PV : SEARCH_NODE_NONPV;
}

/*
    @brief Stability cutoff threshold
    from https://github.com/abulmo/edax-reversi/blob/1ae7c9fe5322ac01975f1b3196e788b0d25c1e10/src/search.c#L108 and modified
*/
// The tables are indexed with the number of discs (search->n_discs), which becomes 64 when the board is full:
// nega_alpha_end_fast_nws() is also called for boards with 4 or less empty squares (from the null window search
// of nega_scout() with 5 empty squares), and then it goes down to the full board with n_discs == 64.
// With HW2 elements, element [64] was read out of the array, and the number of visited nodes depended on
// the value which happened to be placed after the table (the search result was not affected).
// The last element (99: no cutoff, same as 61-63 discs) is for the full board.
constexpr int stability_threshold_nws[HW2 + 1] = {
    99, 99, 99, 99, 99, 99, 99, 99, 
    99, 99, 99, 99, 99, 99, 99, 99, 
    99, 64, 64, 64, 64, 64, 64, 64, 
    64, 62, 62, 60, 60, 58, 58, 56, 
    56, 54, 54, 52, 52, 50, 50, 48, 
    48, 46, 44, 42, 40, 38, 36, 34, 
    32, 30, 28, 26, 24, 22, 20, 16, 
    14, 12, 10, 8, 6, 99, 99, 99,
    99
};

constexpr int stability_threshold[HW2 + 1] = {
    99, 99, 99, 99, 99, 99, 99, 99, 
    99, 99, 99, 99, 99, 99, 99, 99, 
    99, 62, 62, 60, 60, 58, 58, 56, 
    56, 54, 54, 52, 52, 50, 50, 48, 
    48, 46, 46, 44, 44, 42, 42, 40, 
    40, 38, 36, 34, 32, 30, 28, 26, 
    24, 22, 20, 18, 16, 14, 12, 8, 
    6, 4, 2, 0, -2, 99, 99, 99,
    99
};

/*
    @brief board division

    used for parity calculation
*/
constexpr uint_fast8_t cell_div4[HW2] = {
    1, 1, 1, 1, 2, 2, 2, 2, 
    1, 1, 1, 1, 2, 2, 2, 2, 
    1, 1, 1, 1, 2, 2, 2, 2, 
    1, 1, 1, 1, 2, 2, 2, 2, 
    4, 4, 4, 4, 8, 8, 8, 8, 
    4, 4, 4, 4, 8, 8, 8, 8, 
    4, 4, 4, 4, 8, 8, 8, 8, 
    4, 4, 4, 4, 8, 8, 8, 8
};

/*
    @brief a table for parity-based move ordering
*/
constexpr uint64_t parity_table[16] = {
    0x0000000000000000ULL, 0x000000000F0F0F0FULL, 0x00000000F0F0F0F0ULL, 0x00000000FFFFFFFFULL,
    0x0F0F0F0F00000000ULL, 0x0F0F0F0F0F0F0F0FULL, 0x0F0F0F0FF0F0F0F0ULL, 0x0F0F0F0FFFFFFFFFULL,
    0xF0F0F0F000000000ULL, 0xF0F0F0F00F0F0F0FULL, 0xF0F0F0F0F0F0F0F0ULL, 0xF0F0F0F0FFFFFFFFULL,
    0xFFFFFFFF00000000ULL, 0xFFFFFFFF0F0F0F0FULL, 0xFFFFFFFFF0F0F0F0ULL, 0xFFFFFFFFFFFFFFFFULL
};

/*
    @brief a table for cell-based move ordering
*/
constexpr int N_STATIC_CELL_PRIORITY = 4;
constexpr uint64_t static_cell_priority[N_STATIC_CELL_PRIORITY] = {
    0x8100000000000081ULL, // corner
    0x00003C24243C0000ULL, // box
    0x3C3CC3C3C3C33C3CULL, // block
    0x42C300000000C342ULL  // X, C
};



/*
    @brief Killer move constants
*/
#if USE_KILLER_MOVE_MO
constexpr int MAX_PLY = 65;

/*
    @brief History and Counter Move constants
*/
constexpr int HISTORY_MAX = 16384;  // Maximum history value
constexpr int HISTORY_SCALE = 16;   // History aging factor
constexpr int HISTORY_ORDERING_SHIFT = 5;
constexpr int HISTORY_ORDERING_MAX_BONUS = 128;
#endif


inline void calc_eval_features(Board *board, Eval_search *eval);
inline void eval_undo(Eval_search *eval);
inline void eval_undo_endsearch(Eval_search *eval);
#if USE_SIMD
inline void eval_move(Eval_search *eval, const Flip *flip, const Board *board);
inline void eval_move_from_sibling_base(
    Eval_search *eval,
    const Flip *flip,
    const Eval_features *sibling_base
);
inline void eval_pass(Eval_search *eval, const Board *board);
#ifdef EGAROUCID_NNUE_OWN_LANES
inline void nnue_lanes_move(Eval_search *eval, const Flip *flip);
#endif
inline void eval_move_endsearch(Eval_search *eval, const Flip *flip, const Board *board);
inline void eval_prepare_move_endsearch_sibling_base(
    const Eval_search *eval,
    const Board *board,
    __m256i *sibling_base
);
inline void eval_move_endsearch_from_sibling_base(
    Eval_search *eval,
    const Flip *flip,
    const __m256i *sibling_base
);
inline void eval_pass_endsearch(Eval_search *eval, const Board *board);
#else
inline void eval_move(Eval_search *eval, const Flip *flip);
inline void eval_pass(Eval_search *eval);
inline void eval_move_endsearch(Eval_search *eval, const Flip *flip);
inline void eval_pass_endsearch(Eval_search *eval);
#endif



/*
    @brief Search result structure

    Used for returning the result

    @param policy               selected move
    @param value                value
    @param depth                search depth
    @param time                 elapsed time
    @param nodes                number of nodes visited
    @param clog_time            elapsed time for clog search
    @param clog_nodes           number of nodes visited for clog search
    @param nps                  NPS (Nodes Per Second)
    @param is_end_search        search till the end?
    @param probability          MPC (Multi-ProbCut) probability [%]
    @param is_exact_lower_bound value is a 100% lower-bound proof, not an exact score
*/
struct Search_result {
    int level;
    int_fast8_t policy;
    int value;
    int depth;
    uint64_t time;
    uint64_t nodes;
    uint64_t clog_time;
    uint64_t clog_nodes;
    uint64_t nps;
    bool is_end_search;
    double probability;
    bool is_exact_lower_bound;

    Search_result() 
        : level(0), policy(MOVE_UNDEFINED), value(SCORE_UNDEFINED), depth(-1), time(0), nodes(0), clog_time(0), clog_nodes(0), nps(0), is_end_search(false), probability(0), is_exact_lower_bound(false) {}

    bool operator<(const Search_result &another) const {
        if (depth == SEARCH_BOOK && another.depth != SEARCH_BOOK) {
            return false;
        } else if (depth != SEARCH_BOOK && another.depth == SEARCH_BOOK) {
            return true;
        }
        return value < another.value;
    }

    bool operator>(const Search_result &another) const {
        if (another.depth == SEARCH_BOOK && depth != SEARCH_BOOK) {
            return false;
        } else if (another.depth != SEARCH_BOOK && depth == SEARCH_BOOK) {
            return true;
        }
        return value > another.value;
    }
};

/*
    @brief Analyze result structure

    Used in `analyze` command

    @param played_move          played move
    @param played_score         score of played move
    @param played_depth         depth of search for played_score calculation
    @param played_probability   probability of search for played_score calculation
    @param alt_move             alternative best move
    @param alt_score            score of alternative move
    @param alt_depth            depth of search for alt_score calculation
    @param alt_probability      probability of search for alt_score calculation
*/
struct Analyze_result {
    int played_move;
    int played_score;
    int played_depth;
    double played_probability;
    int alt_move;
    int alt_score;
    int alt_depth;
    double alt_probability;
};

/*
    @brief Search structure

    Used in midgame / endgame search

    @param board                board to solve
    @param n_discs              number of discs on the board
    @param parity               parity of the board
    @param mpc_level            MPC (Multi-ProbCut) probability level
    @param n_nodes              number of visited nodes
    @param pv_extension_empties empty-square trigger for PV extension
    @param n_pv_extensions      number of PV-to-end transitions
    @param eval_features        features of pattern evaluation
    @param eval_feature_reversed    need to swap player in evaluation?
    @param use_multi_thread     use parallel search?
*/
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
struct Search_node_budget_exhausted {};
#define EGAROUCID_COUNT_SEARCH_NODE(search) (search)->count_screen_node()
#else
#define EGAROUCID_COUNT_SEARCH_NODE(search) ++search->n_nodes
#endif

class Search {
    public:
        Board board;
        int_fast8_t root_n_discs;
        int_fast8_t n_discs;
        uint_fast8_t parity;
        uint_fast8_t mpc_level;
        uint8_t mpc_probe_nesting = 0;
        bool in_end_mpc_probe = false;  // inside an MPC probe started from an endgame node
        uint64_t n_nodes;
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
        uint64_t screen_node_limit = UINT64_MAX;
        bool screen_node_interrupted = false;

        inline void count_screen_node() {
            // The timed ladder installs limits only for single-thread searches.
            if (n_nodes == screen_node_limit) throw Search_node_budget_exhausted{};
            ++n_nodes;
        }
#endif
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
        uint64_t n_ybwc_wasted = 0; // union of wasted subtrees, never nested double counts
#endif
        Eval_search eval;
        bool use_multi_thread;
#if EGAROUCID_PV_MO_ACC95
        bool pv_acc95_probe_search = false;
#endif
        thread_id_t thread_id;
#if USE_SEARCH_STATISTICS
        uint64_t n_nodes_discs[HW2];
#endif
        bool is_presearch;
        bool use_dim0_mpc_eval = false;
        Move_ordering_policy move_ordering_policy;
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION
        bool use_separate_shallow_evaluation = false;
        bool share_separate_shallow_eval_tt = false;
        Move_ordering_model separate_shallow_model = Move_ordering_model::ordinary;
#endif
        int lazy_smp_worker_idx = 0;
        int mid_split_task_limit = ybwc_mid_split_task_limit;
        int tt_nonexact_bound_min_ply = 0;
        int_fast8_t pv_extension_empties = PV_EXTENSION_DISABLED;
        uint64_t n_pv_extensions = 0;

        inline bool can_use_tt_nonexact_bounds() const {
            return n_discs - root_n_discs >= tt_nonexact_bound_min_ply;
        }

        inline bool can_use_tt_eval_bounds() const {
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION
            return !use_separate_shallow_evaluation || share_separate_shallow_eval_tt;
#else
            return true;
#endif
        }

        inline void configure_move_ordering(const int depth, const bool is_end_search) {
#if USE_SEPARATE_MID_MOVE_ORDERING_EVALUATION && !defined(USE_NNUE_EVALUATION)
            move_ordering_policy = eval_move_ordering_auto_enabled
                ? select_move_ordering_policy(depth, is_end_search, mpc_level)
                : Move_ordering_policy{};
#endif
        }

        inline void configure_pv_extension(const int depth, const bool is_end_search) {
            pv_extension_empties = is_end_search
                ? PV_EXTENSION_DISABLED
                : get_pv_extension_empties(depth, HW2 - root_n_discs);
        }

#if USE_KILLER_MOVE_MO
        // Killer move support
        int killer1[MAX_PLY];
        int killer2[MAX_PLY];
        
        // History heuristic (move ordering based on past performance)
        // Use smaller history table to avoid stack overflow
        int history[HW2][HW2];  // Continuation history indexed by previous move and current move
        
        // Counter move heuristic (response to previous move)
        int counter_moves[HW2];  // counter_moves[prev_move] = best_response
        
        // Move history for tracking previous moves
        int move_history[MAX_PLY];  // move_history[ply] = move_position
#endif

    private:
        /*
            @brief parity of the number of empty squares in each quadrant (bit 0-3, same order as cell_div4)

            Used by the constructors (the same 5 lines were written in 3 of them).
        */
        inline uint_fast8_t calc_parity() const {
            uint64_t empty = ~(board.player | board.opponent);
            uint_fast8_t res = 1 & pop_count_ull(empty & 0x000000000F0F0F0FULL);
            res |= (1 & pop_count_ull(empty & 0x00000000F0F0F0F0ULL)) << 1;
            res |= (1 & pop_count_ull(empty & 0x0F0F0F0F00000000ULL)) << 2;
            res |= (1 & pop_count_ull(empty & 0xF0F0F0F000000000ULL)) << 3;
            return res;
        }

    public:

        Search() {};

        Search(const Board *board_, uint_fast8_t mpc_level_, bool use_multi_thread_, bool is_presearch_)
            : board(board_->copy()), root_n_discs(board_->n_discs()), n_discs(board_->n_discs()), mpc_level(mpc_level_), use_multi_thread(use_multi_thread_), n_nodes(0), is_presearch(is_presearch_), thread_id(THREAD_ID_NONE) {
            parity = calc_parity();
            calc_eval_features(&board, &eval);
#if USE_KILLER_MOVE_MO
            clear_killers();
            clear_history();
            clear_counter_moves();
            clear_move_history();
#endif
        }

        Search(uint64_t board_player, uint64_t board_opponent, uint_fast8_t mpc_level_, bool use_multi_thread_, bool is_presearch_)
            : board(Board{board_player, board_opponent}), root_n_discs(pop_count_ull(board_player | board_opponent)), n_discs(pop_count_ull(board_player | board_opponent)), mpc_level(mpc_level_), use_multi_thread(use_multi_thread_), n_nodes(0), is_presearch(is_presearch_), thread_id(THREAD_ID_NONE) {
            parity = calc_parity();
            calc_eval_features(&board, &eval);
#if USE_KILLER_MOVE_MO
            clear_killers();
            clear_history();
            clear_counter_moves();
            clear_move_history();
#endif
        }

        Search(uint64_t board_player, uint64_t board_opponent, int_fast8_t n_discs_, uint_fast8_t parity_, uint_fast8_t mpc_level_, bool use_multi_thread_, bool is_presearch_, thread_id_t thread_id_)
            : board(Board(board_player, board_opponent)), root_n_discs(n_discs_), n_discs(n_discs_), parity(parity_), mpc_level(mpc_level_), use_multi_thread(use_multi_thread_), n_nodes(0), is_presearch(is_presearch_), thread_id(thread_id_) {
            calc_eval_features(&board, &eval);
#if USE_KILLER_MOVE_MO
            clear_killers();
            clear_history();
            clear_counter_moves();
            clear_move_history();
#endif
        }

        /*
            @brief Initialize with board

            @param init_board           a board to set
        */
        Search(const Board *board_)
            : board(board_->copy()), root_n_discs(board_->n_discs()), n_discs(board_->n_discs()), thread_id(THREAD_ID_NONE) {
            parity = calc_parity();
            calc_eval_features(&board, &eval);
#if USE_KILLER_MOVE_MO
            clear_killers();
            clear_history();
            clear_counter_moves();
            clear_move_history();
#endif
        }
        

        /*
            @brief Move board and other variables

            @param flip                 Flip information
        */
        inline void move(const Flip *flip) {
#if USE_SIMD
            eval_move(&eval, flip, &board); // must be done before board move
#else
            eval_move(&eval, flip);
#endif
            board.move_board(flip);
            ++n_discs;
            parity ^= cell_div4[flip->pos];
#if USE_KILLER_MOVE_MO
            // Record move in history
            record_move(flip->pos);
#endif
        }

#if USE_SIMD
        /*
            Move with SIMD evaluation features materialized from a base shared
            by sibling moves.  Keep every observable Search::move side effect
            and their order after the feature update.
        */
        inline void move_with_sibling_eval(
            const Flip *flip,
            const Eval_features *sibling_base
        ) {
            eval_move_from_sibling_base(&eval, flip, sibling_base);
#ifdef EGAROUCID_NNUE_OWN_LANES
            nnue_lanes_move(&eval, flip);
#endif
            board.move_board(flip);
            ++n_discs;
            parity ^= cell_div4[flip->pos];
#if USE_KILLER_MOVE_MO
            record_move(flip->pos);
#endif
        }
#endif

        /*
            @brief Undo board and other variables

            @param flip                 Flip information
        */
        inline void undo(const Flip *flip) {
            eval_undo(&eval);
            board.undo_board(flip);
            --n_discs;
            parity ^= cell_div4[flip->pos];
        }

        /*
            @brief pass board
        */
        inline void pass() {
#if USE_SIMD
            eval_pass(&eval, &board); // must be done before board pass
#else
            eval_pass(&eval);
#endif
            board.pass();
        }

        /*
            @brief Move board and other variables

            @param flip                 Flip information
        */
        inline void move_endsearch(const Flip *flip) {
#if USE_SIMD
            eval_move_endsearch(&eval, flip, &board); // must be done before board move
#else
            eval_move_endsearch(&eval, flip);
#endif
            board.move_board(flip);
            ++n_discs;
            parity ^= cell_div4[flip->pos];
        }

#if USE_SIMD
        inline void move_endsearch_with_sibling_eval(
            const Flip *flip,
            const __m256i *sibling_base
        ) {
            eval_move_endsearch_from_sibling_base(&eval, flip, sibling_base);
            board.move_board(flip);
            ++n_discs;
            parity ^= cell_div4[flip->pos];
        }
#endif

        /*
            @brief Undo board and other variables

            @param flip                 Flip information
        */
        inline void undo_endsearch(const Flip *flip) {
            eval_undo_endsearch(&eval);
            board.undo_board(flip);
            --n_discs;
            parity ^= cell_div4[flip->pos];
        }

        /*
            @brief pass board
        */
        inline void pass_endsearch() {
#if USE_SIMD
            eval_pass_endsearch(&eval, &board); // must be done before board pass
#else
            eval_pass_endsearch(&eval);
#endif
            board.pass();
        }

        /*
            @brief Move board and other variables except eval_features

            @param flip                 Flip information
        */
        inline void move_noeval(const Flip *flip) {
            board.move_board(flip);
            ++n_discs;
            parity ^= cell_div4[flip->pos];
        }

        /*
            @brief Undo board and other variables except eval_features

            @param flip                 Flip information
        */
        inline void undo_noeval(const Flip *flip) {
            board.undo_board(flip);
            --n_discs;
            parity ^= cell_div4[flip->pos];
        }

        /*
            @brief pass board except eval_features
        */
        inline void pass_noeval() {
            board.pass();
        }

        /*
            @brief Move board and other variables except eval_features

            @param flip                 Flip information
        */
        inline void move_lastN(const Flip *flip) {
            board.move_board(flip);
            #if !USE_SIMD
                parity ^= cell_div4[flip->pos];
            #endif
        }

        /*
            @brief Undo board and other variables except eval_features

            @param flip                 Flip information
        */
        inline void undo_lastN(const Flip *flip) {
            board.undo_board(flip);
#if !USE_SIMD
            parity ^= cell_div4[flip->pos];
#endif
        }

        /*
            @brief Get evaluation phase
        */
        inline int phase() {
            return (n_discs - 4) / PHASE_N_DISCS;
            //return std::min(N_PHASES - 1, (n_discs - 4) / PHASE_N_DISCS);
        }

        /*
            @brief Get current ply (search depth from root)
        */
        inline int get_ply() const {
            return n_discs - root_n_discs;
        }

#if USE_KILLER_MOVE_MO
        /*
            @brief Clear killer moves table
        */
        inline void clear_killers() {
            for (int i = 0; i < MAX_PLY; ++i) {
                killer1[i] = -1;
                killer2[i] = -1;
            }
        }

        /*
            @brief Update killer move
        */
        inline void update_killer(int pos) {
            int ply = get_ply();
            if (ply < 0 || ply >= MAX_PLY) return;  // Use MAX_PLY instead of hardcoded 128
            if (pos < 0 || pos >= HW2) return;       // Check pos bounds
            if (pos == killer1[ply]) return;
            killer2[ply] = killer1[ply];
            killer1[ply] = pos;
        }

        /*
            @brief Get killer bonus for move ordering
        */
        inline int get_killer_bonus(int pos) const {
            int ply = get_ply();
            if (ply < 0 || ply >= MAX_PLY) return 0;
            if (pos == killer1[ply]) return 2;
            else if (pos == killer2[ply]) return 1;
            return 0;
        }

        /*
            @brief Clear history table
        */
        inline void clear_history() {
            for (int i = 0; i < HW2; ++i) {
                for (int j = 0; j < HW2; ++j) {
                    history[i][j] = 0;
                }
            }
        }

        /*
            @brief Clear counter moves table
        */
        inline void clear_counter_moves() {
            for (int i = 0; i < HW2; ++i) {
                counter_moves[i] = -1;
            }
        }

        /*
            @brief Clear move history
        */
        inline void clear_move_history() {
            for (int i = 0; i < MAX_PLY; ++i) {
                move_history[i] = -1;
            }
        }

        /*
            @brief Update history heuristic
        */
        inline void update_history(int from_pos, int to_pos, int depth) {
            if (from_pos < 0 || from_pos >= HW2 || to_pos < 0 || to_pos >= HW2) {
                return;
            }
            int bonus = depth * depth;
            history[from_pos][to_pos] += bonus;
            // Prevent overflow
            if (history[from_pos][to_pos] > HISTORY_MAX) {
                age_history();
            }
        }

        /*
            @brief Age history table to prevent overflow
        */
        inline void age_history() {
            for (int i = 0; i < HW2; ++i) {
                for (int j = 0; j < HW2; ++j) {
                    history[i][j] /= HISTORY_SCALE;
                }
            }
        }

        /*
            @brief Update counter move
        */
        inline void update_counter_move(int prev_pos, int counter_pos) {
            if (prev_pos >= 0 && prev_pos < HW2 && counter_pos >= 0 && counter_pos < HW2) {
                counter_moves[prev_pos] = counter_pos;
            }
        }

        /*
            @brief Get history bonus for move ordering
        */
        inline int get_history_bonus(int from_pos, int to_pos) const {
            if (from_pos < 0 || from_pos >= HW2 || to_pos < 0 || to_pos >= HW2) return 0;
            return std::min(HISTORY_ORDERING_MAX_BONUS, history[from_pos][to_pos] >> HISTORY_ORDERING_SHIFT);
        }

        /*
            @brief Get counter move bonus
        */
        inline int get_counter_move_bonus(int prev_pos, int current_pos) const {
            if (prev_pos < 0 || prev_pos >= HW2) return 0;
            return (counter_moves[prev_pos] == current_pos);
        }

        /*
            @brief Record move in history and update prev_pos
        */
        inline void record_move(int pos) {
            int ply = get_ply();
            if (ply >= 0 && ply < MAX_PLY && pos >= 0 && pos < HW2) {
                move_history[ply] = pos;
            }
        }

        /*
            @brief Get previous move position
        */
        inline int get_prev_move() const {
            int ply = get_ply();
            if (ply > 0 && ply <= MAX_PLY) {
                return move_history[ply - 1];
            }
            return -1;
        }

        /*
            @brief Update heuristics after a beta cutoff
        */
        inline void update_heuristics_on_cutoff(int pos, int depth) {
            int prev_pos = get_prev_move();
            
            // Update killer moves
            update_killer(pos);
            
            // Update history
            if (prev_pos >= 0) {
                update_history(prev_pos, pos, depth);
            }
            
            // Update counter move
            update_counter_move(prev_pos, pos);
        }
#endif
};

/*
    @brief Clog search result structure

    @param pos                  position to put
    @param val                  the exact score
*/
struct Clog_result {
    uint_fast8_t pos;
    int val;
};

/*
    @brief Flip structure with more information

    @param flip                 flip information
    @param value                the move ordering value
    @param n_legal              next legal moves as a bitboard for reusing
*/
struct Flip_value {
#if EGAROUCID_YBWC_PREDICT && EGAROUCID_YBWC_ALL_SPLIT_PARENT
    Nws_expected_node expected_node = Nws_expected_node::unknown;
#endif
    Flip flip;
    int value;
    int static_eval;
    uint64_t n_legal;

#ifdef EGAROUCID_MO_METADATA
    int mo_value; // child perspective, search units
    int mo_weight;
    bool mo_tt_value;
#endif

    Flip_value() = default;

    bool operator<(const Flip_value &another) const{
        return value < another.value;
    }

    bool operator>(const Flip_value &another) const{
        return value > another.value;
    }
};

inline void calc_flip_value(Flip_value *flip_value, Board *board, const uint_fast8_t cell) {
#if EGAROUCID_YBWC_PREDICT && EGAROUCID_YBWC_ALL_SPLIT_PARENT
    flip_value->expected_node = Nws_expected_node::unknown;
#endif
    calc_flip(&flip_value->flip, board, cell);
    flip_value->value = 0;
    flip_value->static_eval = SEARCH_SCORE_UNDEFINED;
    flip_value->n_legal = LEGAL_UNDEFINED;
#ifdef EGAROUCID_MO_METADATA
    flip_value->mo_value = SEARCH_SCORE_UNDEFINED;
    flip_value->mo_weight = 0;
    flip_value->mo_tt_value = false;
#endif
}

#ifndef EGAROUCID_MO_METADATA
#if EGAROUCID_YBWC_PREDICT && EGAROUCID_YBWC_ALL_SPLIT_PARENT
static_assert(sizeof(Flip_value) == 40);
#else
static_assert(sizeof(Flip_value) == 32);
#endif
#endif

inline Nws_node_hint tt_nws_hint(const Flip_value &move, bool is_end_search) {
#if EGAROUCID_ESC_SKIP
    if (is_end_search) return Nws_node_hint::end_child(move.static_eval);
#endif
    return Nws_node_hint::no_static_eval();
}

inline Nws_node_hint child_nws_hint(const Flip_value &move, const bool is_end_search) {
    const auto hint = is_end_search
#if EGAROUCID_ESC_SKIP
        ? Nws_node_hint::end_child(move.static_eval)
#else
        ? Nws_node_hint::no_static_eval()
#endif
        : Nws_node_hint::from_optional_static_eval(move.static_eval);
#if EGAROUCID_YBWC_PREDICT && EGAROUCID_YBWC_ALL_SPLIT_PARENT
    return hint.with_expected(move.expected_node);
#else
    return hint;
#endif
}

#if defined(USE_NNUE_EVALUATION)
#include "./../tools/evaluation/nnue/evaluate_nnue_search_impl.hpp"
#endif
