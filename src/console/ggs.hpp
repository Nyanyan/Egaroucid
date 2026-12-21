/*
    Egaroucid Project

    @file ggs.hpp
        Telnet client for Generic Game Server https://skatgame.net/mburo/ggs/
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/
#pragma once
#include <algorithm>
#include <atomic>
#include <deque>
#include <stdexcept>
#include <thread>
#include <filesystem>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "./../engine/engine_all.hpp"
#include "./../engine/contest_book.hpp"
#include "option.hpp"
#include "util.hpp"
#include "search_progress.hpp"
#pragma comment(lib, "ws2_32.lib")

#define GGS_URL "skatgame.net"
#define GGS_PORT 5000
// Optional endpoint overrides; an unset variable preserves the upstream default.
inline const char *ggs_target_host() {
    const char *value = std::getenv("EGAROUCID_GGS_HOST");
    return value && *value ? value : GGS_URL;
}
inline int ggs_target_port() {
    const char *value = std::getenv("EGAROUCID_GGS_PORT");
    if (!value || !*value) return GGS_PORT;
    char *end = nullptr;
    const long port = std::strtol(value, &end, 10);
    if (*end || port < 1 || port > 65535) {
        std::cerr << "[FATAL] Invalid EGAROUCID_GGS_PORT" << std::endl;
        std::exit(1);
    }
    return static_cast<int>(port);
}
#define GGS_READY "READY"
#define GGS_REPLY_HEADER "GGS RECV> "
#define GGS_SEND_HEADER "GGS SEND> "
#define GGS_INFO_HEADER "GGS INFO> "
#define GGS_RECEIVE_BUFFER_SIZE 20000
#define GGS_CONNECTION_CLOSED_TOKEN "__EGAROUCID_GGS_CONNECTION_CLOSED__"

#define TELNET_SE 240
#define TELNET_SB 250
#define TELNET_WILL 251
#define TELNET_WONT 252
#define TELNET_DO 253
#define TELNET_DONT 254
#define TELNET_IAC 255
#define TELNET_ECHO 1
#define TELNET_SUPPRESS_GO_AHEAD 3

#define GGS_NON_SYNCHRO_ID 0

#define GGS_SEND_EMPTY_INTERVAL 180000ULL // 3 minutes

#define GGS_USE_PONDER true
#define GGS_N_PONDER_PARALLEL 1

std::atomic_bool ggs_socket_closing(false);
#if IS_GGS_TOURNAMENT
    #ifndef GGS_TOURNAMENT_NON_PRIORITIZED_THREADS
        #define GGS_TOURNAMENT_NON_PRIORITIZED_THREADS 0
    #endif
    #ifndef GGS_TOURNAMENT_NON_PRIORITIZED_MIN_FULL_THREADS
        #define GGS_TOURNAMENT_NON_PRIORITIZED_MIN_FULL_THREADS 6
    #endif
    #ifndef GGS_TOURNAMENT_TERMINATE_ALL_PONDERS_MAX_DISCS
        #define GGS_TOURNAMENT_TERMINATE_ALL_PONDERS_MAX_DISCS 36
    #endif
    #ifndef GGS_TOURNAMENT_CLEAR_TT_ON_MATCH_END
        #define GGS_TOURNAMENT_CLEAR_TT_ON_MATCH_END true
    #endif
constexpr int GGS_NON_PRIORITIZED_THREADS = GGS_TOURNAMENT_NON_PRIORITIZED_THREADS;
constexpr int GGS_NON_PRIORITIZED_MIN_FULL_THREADS = GGS_TOURNAMENT_NON_PRIORITIZED_MIN_FULL_THREADS;
constexpr int GGS_TERMINATE_ALL_PONDERS_MAX_DISCS = GGS_TOURNAMENT_TERMINATE_ALL_PONDERS_MAX_DISCS;
constexpr bool GGS_CLEAR_TT_ON_MATCH_END = GGS_TOURNAMENT_CLEAR_TT_ON_MATCH_END;
#else
constexpr int GGS_NON_PRIORITIZED_THREADS = 1;
constexpr int GGS_NON_PRIORITIZED_MIN_FULL_THREADS = 12;
constexpr int GGS_TERMINATE_ALL_PONDERS_MAX_DISCS = 0;
constexpr bool GGS_CLEAR_TT_ON_MATCH_END = true;
#endif

struct GGS_Clock_Params {
    bool initialized;
    uint64_t initial_msec;
    uint64_t increment_msec;
    uint64_t extension_msec;
    int initial_moves;
    int increment_moves;
    int extension_moves;
    bool initial_loss;
    bool increment_add;
    bool extension_add;

    GGS_Clock_Params()
        : initialized(false),
          initial_msec(0),
          increment_msec(0),
          extension_msec(0),
          initial_moves(0),
          increment_moves(1),
          extension_moves(0),
          initial_loss(true),
          increment_add(true),
          extension_add(true) {}
};

// Trust mode charges the client-measured move time, so network lag no longer eats into this margin.
inline uint64_t ggs_time_safety_margin_msec(uint64_t remaining_time_msec) {
    if (remaining_time_msec > 120000ULL) {
        return 3000ULL;
    }
    if (remaining_time_msec > 60000ULL) {
        return 2500ULL;
    }
    if (remaining_time_msec > 30000ULL) {
        return 2000ULL;
    }
    if (remaining_time_msec > 10000ULL) {
        return 1500ULL;
    }
    if (remaining_time_msec > 3000ULL) {
        return 1000ULL;
    }
    if (remaining_time_msec > 1000ULL) {
        return 1000ULL;
    }
    return 1000ULL;
}

inline uint64_t ggs_clock_future_increment_msec(const Board &board, const GGS_Clock_Params &clock) {
    if (!clock.initialized || clock.increment_msec == 0ULL || !clock.increment_add || clock.increment_moves <= 0) {
        return 0ULL;
    }
    const int n_empties = HW2 - board.n_discs();
    const uint64_t remaining_own_moves = std::max(1, (n_empties + 1) / 2);
    return clock.increment_msec * remaining_own_moves / (uint64_t)clock.increment_moves;
}

inline uint64_t ggs_clock_adjusted_time_for_allocation(const Board &board, uint64_t safe_remaining_time_msec, uint64_t raw_remaining_time_msec, const GGS_Clock_Params &clock) {
    const uint64_t future_increment = ggs_clock_future_increment_msec(board, clock);
    if (future_increment == 0ULL) {
        return safe_remaining_time_msec;
    }
    const uint64_t activation_time = clock.increment_msec * 2ULL + ggs_time_safety_margin_msec(raw_remaining_time_msec);
    if (raw_remaining_time_msec <= activation_time) {
        return safe_remaining_time_msec;
    }
    return safe_remaining_time_msec + std::min<uint64_t>(future_increment, safe_remaining_time_msec * 2ULL);
}

inline uint64_t ggs_subtract_elapsed_or_floor(uint64_t remaining_time_msec, uint64_t elapsed_msec) {
    if (remaining_time_msec > elapsed_msec + 1ULL) {
        return remaining_time_msec - elapsed_msec;
    }
    return 1ULL;
}

inline bool ggs_engine_show_log(const Options *options) {
#if IS_GGS_TOURNAMENT
    return options->show_log || options->log_to_file;
#else
    return options->show_log;
#endif
}

Search_result ggs_fallback_search_result(Board board) {
    Search_result res;
    uint64_t legal = board.get_legal();
    if (legal == 0ULL) {
        res.policy = MOVE_PASS;
        res.value = 0;
        return res;
    }
    uint64_t preferred = legal & 0x8100000000000081ULL;
    uint64_t candidates = preferred ? preferred : legal;
    res.policy = first_bit(&candidates);
    res.value = mid_evaluate(&board);
    res.depth = 0;
    res.probability = 0;
    return res;
}

struct GGS_Board {
    std::string game_id;
    bool is_synchro;
    int synchro_id;
    int last_move;
    std::string player_black;
    uint64_t remaining_seconds_black;
    std::string player_white;
    uint64_t remaining_seconds_white;
    Board board;
    int player_to_move;
    GGS_Clock_Params clock;
    uint64_t received_time; // tim() when this update arrived; 0 if unknown

    GGS_Board() {
        game_id = "";
        is_synchro = false;
        synchro_id = -1;
        last_move = -1;
        player_black = "";
        remaining_seconds_black = 0;
        player_white = "";
        remaining_seconds_white = 0;
        board.player = 0;
        board.opponent = 0;
        player_to_move = -1;
        received_time = 0;
    }

    bool is_valid() const {
        return (board.player != 0 || board.opponent != 0) && player_to_move != -1;
    }
};

struct GGS_Match {
    std::string game_id;
    std::string initial_board;
    std::string transcript;
    int result_black;
    std::string player_black;
    std::string player_white;
    
    void init() {
        game_id = "";
    }

    bool is_initialized() {
        return game_id == "";
    }
};

void ggs_print_info(std::string str, Options *options);
void ggs_print_debug(std::string str, Options *options);

struct GGS_Contest_Book_Move {
    int policy;
    int count;

    GGS_Contest_Book_Move()
        : policy(MOVE_UNDEFINED), count(0) {}

    GGS_Contest_Book_Move(int policy_, int count_)
        : policy(policy_), count(count_) {}
};

struct GGS_Synchro_Search_Record {
    bool valid;
    std::string match_id;
    std::string game_id;
    int n_discs;
    Search_result result;
    uint64_t updated_time;

    GGS_Synchro_Search_Record()
        : valid(false), n_discs(0), updated_time(0) {}

    void clear() {
        valid = false;
        match_id.clear();
        game_id.clear();
        n_discs = 0;
        result = Search_result();
        updated_time = 0;
    }
};

struct GGS_Synchro_Time_Context {
    bool has_pair_result;
    std::string pair_game_id;
    int pair_n_discs;
    int pair_value;
    int pair_depth;
    double pair_probability;
    bool pair_is_end_search;
    bool pair_value_is_proven;

    GGS_Synchro_Time_Context()
        : has_pair_result(false),
          pair_n_discs(0),
          pair_value(0),
          pair_depth(0),
          pair_probability(0),
          pair_is_end_search(false),
          pair_value_is_proven(false) {}
};

using GGS_Contest_Book_Move_Table = std::unordered_map<std::string, GGS_Contest_Book_Move>;
using GGS_Ponder_Result_Table = std::unordered_map<std::string, Search_result>;

constexpr int GGS_CONTEST_BOOK_GAME_LOG_WEIGHT = 2;
constexpr int GGS_CONTEST_BOOK_LIVE_OPPONENT_WEIGHT = 3;
#if IS_GGS_TOURNAMENT
constexpr size_t GGS_CONTEST_BOOK_GAME_LOG_MAX_FILES = 256;
constexpr int GGS_SYNCHRO_PAIR_CONTEXT_MAX_DISC_GAP = 12;
#endif

inline std::string ggs_contest_book_move_key(const Board &board) {
    return board.to_str();
}

inline std::string ggs_synchro_match_id(const std::string &game_id) {
    size_t last_dot = game_id.rfind('.');
    if (last_dot == std::string::npos) {
        return game_id;
    }
    return game_id.substr(0, last_dot);
}

inline bool ggs_is_legal_move(const Board &board, int policy) {
    return is_valid_policy(policy) && (board.get_legal() & (1ULL << policy));
}

inline std::string ggs_policy_to_text(int policy) {
    if (policy == MOVE_PASS) {
        return "pa";
    }
    if (is_valid_policy(policy)) {
        return idx_to_coord(policy);
    }
    return "undefined";
}

inline bool ggs_is_usable_ponder_result(const Board &board, const Search_result &result) {
    if (
        !result.is_end_search ||
        result.depth < HW2 - board.n_discs() ||
        result.is_exact_lower_bound ||
        !is_valid_policy(result.policy) ||
        !(board.get_legal() & (1ULL << result.policy))
    ) {
        return false;
    }
    return result.probability == 100;
}

inline bool ggs_is_cacheable_ponder_result(const Search_result &result) {
    return result.is_end_search && !result.is_exact_lower_bound && result.probability == 100 && is_valid_policy(result.policy);
}

Search_result ggs_get_ponder_result(const GGS_Ponder_Result_Table &ponder_results, const Board &board) {
    auto it = ponder_results.find(board.to_str());
    if (it == ponder_results.end() || !ggs_is_usable_ponder_result(board, it->second)) {
        return Search_result();
    }
    return it->second;
}

Search_result ggs_contest_book_search_result(Board board, int policy) {
    Search_result res = ggs_fallback_search_result(board);
    res.policy = policy;
    res.value = mid_evaluate(&board);
    res.depth = 0;
    res.probability = 0;
    return res;
}

inline bool ggs_should_play_contest_book_move(const Board &board, int policy, int contest_book_weight) {
    if (!ggs_is_legal_move(board, policy)) {
        return false;
    }
#if IS_GGS_TOURNAMENT
    return board.n_discs() <= 20 && contest_book_weight >= GGS_CONTEST_BOOK_LIVE_OPPONENT_WEIGHT;
#else
    return board.n_discs() <= 20;
#endif
}

inline bool ggs_should_override_with_contest_book_move(const Board &board, int policy, int contest_book_weight, const Search_result &search_result) {
    if (search_result.is_exact_lower_bound || ai_search_result_has_exact_value(board.n_discs(), search_result)) {
        return false;
    }
    if (!ggs_is_legal_move(board, policy) || policy == search_result.policy) {
        return false;
    }
#if IS_GGS_TOURNAMENT
    if (contest_book_weight < GGS_CONTEST_BOOK_GAME_LOG_WEIGHT) {
        return false;
    }
#else
    (void)contest_book_weight;
#endif
    const int n_discs = board.n_discs();
    if (!is_valid_policy(search_result.policy)) {
        return true;
    }
#if IS_GGS_TOURNAMENT
    const bool live_opponent_move = contest_book_weight >= GGS_CONTEST_BOOK_LIVE_OPPONENT_WEIGHT;
    if (live_opponent_move) {
        if (n_discs <= 24 && (search_result.value <= 8 || search_result.depth < 34 || search_result.probability < 93)) {
            return true;
        }
        if (n_discs <= 30 && (search_result.value <= 2 || search_result.depth < 32 || search_result.probability < 88)) {
            return true;
        }
        if (n_discs <= 32 && (search_result.value <= -2 || search_result.depth < 30)) {
            return true;
        }
    }
    if (n_discs <= 22 && (search_result.value <= -2 || search_result.depth < 29 || search_result.probability < 88)) {
        return true;
    }
    if (n_discs <= 30 && (search_result.value <= -6 || search_result.depth < 27)) {
        return true;
    }
    return false;
#else
    if (n_discs <= 24 && search_result.probability < 93) {
        return true;
    }
    if (n_discs <= 30 && (search_result.value <= -4 || search_result.depth < 27)) {
        return true;
    }
    return false;
#endif
}

int ggs_get_contest_book_move(const GGS_Contest_Book_Move_Table &contest_book_moves, const Board &board, const Options *options) {
    if (!options->contest_book) {
        return MOVE_UNDEFINED;
    }
    auto it = contest_book_moves.find(ggs_contest_book_move_key(board));
    if (it == contest_book_moves.end()) {
        return MOVE_UNDEFINED;
    }
    return ggs_is_legal_move(board, it->second.policy) ? it->second.policy : MOVE_UNDEFINED;
}

int ggs_get_contest_book_move_weight(const GGS_Contest_Book_Move_Table &contest_book_moves, const Board &board, const Options *options) {
    if (!options->contest_book) {
        return 0;
    }
    auto it = contest_book_moves.find(ggs_contest_book_move_key(board));
    if (it == contest_book_moves.end() || !ggs_is_legal_move(board, it->second.policy)) {
        return 0;
    }
    return it->second.count;
}

std::string ggs_search_result_summary(
    const std::string &prefix,
    const GGS_Board &ggs_board,
    const Search_result &search_result,
    int contest_book_policy,
    int contest_book_weight
) {
    std::string msg =
        prefix +
        " game " + ggs_board.game_id +
        " discs " + std::to_string(ggs_board.board.n_discs()) +
        " move " + ggs_policy_to_text(search_result.policy) +
        " value " + std::to_string(search_result.value) +
        " depth " + std::to_string(search_result.depth) +
        "@" + probability_to_str(search_result.probability) + "%" +
        " time " + std::to_string(search_result.time) +
        " nodes " + std::to_string(search_result.nodes) +
        " nps " + std::to_string(search_result.nps) +
        " end " + std::to_string(search_result.is_end_search ? 1 : 0);
    if (search_result.is_exact_lower_bound) {
        msg += " lower_bound 1";
    }
    if (ggs_is_legal_move(ggs_board.board, contest_book_policy)) {
        msg += " contest_book " + ggs_policy_to_text(contest_book_policy) + "x" + std::to_string(contest_book_weight);
    }
    msg += " board " + ggs_board.board.to_str();
    return msg;
}

inline void ggs_log_search_result_summary(
    const std::string &prefix,
    const GGS_Board &ggs_board,
    const Search_result &search_result,
    int contest_book_policy,
    int contest_book_weight,
    Options *options
) {
#if IS_GGS_TOURNAMENT
    ggs_print_info(ggs_search_result_summary(prefix, ggs_board, search_result, contest_book_policy, contest_book_weight), options);
#else
    if (options->show_log) {
        ggs_print_info(ggs_search_result_summary(prefix, ggs_board, search_result, contest_book_policy, contest_book_weight), options);
    }
#endif
}

void ggs_store_synchro_search_record(
    GGS_Synchro_Search_Record records[],
    const GGS_Board &ggs_board,
    const Search_result &search_result
) {
    if (!ggs_board.is_synchro || ggs_board.synchro_id < 0 || ggs_board.synchro_id >= 2) {
        return;
    }
    if (!is_valid_policy(search_result.policy) && search_result.policy != MOVE_PASS) {
        return;
    }
    GGS_Synchro_Search_Record &record = records[ggs_board.synchro_id];
    record.valid = true;
    record.match_id = ggs_synchro_match_id(ggs_board.game_id);
    record.game_id = ggs_board.game_id;
    record.n_discs = ggs_board.board.n_discs();
    record.result = search_result;
    record.updated_time = tim();
}

GGS_Synchro_Time_Context ggs_make_synchro_time_context(
    const GGS_Board &ggs_board,
    const GGS_Synchro_Search_Record records[]
) {
    GGS_Synchro_Time_Context context;
    if (!ggs_board.is_synchro || ggs_board.synchro_id < 0 || ggs_board.synchro_id >= 2) {
        return context;
    }
    const GGS_Synchro_Search_Record &pair_record = records[ggs_board.synchro_id ^ 1];
    if (!pair_record.valid || pair_record.match_id != ggs_synchro_match_id(ggs_board.game_id)) {
        return context;
    }
#if IS_GGS_TOURNAMENT
    const int disc_gap = ggs_board.board.n_discs() > pair_record.n_discs ?
        ggs_board.board.n_discs() - pair_record.n_discs :
        pair_record.n_discs - ggs_board.board.n_discs();
    if (disc_gap > GGS_SYNCHRO_PAIR_CONTEXT_MAX_DISC_GAP) {
        return context;
    }
#endif
    if (pair_record.result.depth <= 0 && pair_record.result.probability <= 0 && !pair_record.result.is_end_search) {
        return context;
    }
    context.has_pair_result = true;
    context.pair_game_id = pair_record.game_id;
    context.pair_n_discs = pair_record.n_discs;
    context.pair_value = pair_record.result.value;
    context.pair_depth = pair_record.result.depth;
    context.pair_probability = pair_record.result.probability;
    context.pair_is_end_search = pair_record.result.is_end_search;
    context.pair_value_is_proven = ai_search_result_has_proven_lower_bound(pair_record.n_discs, pair_record.result);
    return context;
}

void ggs_apply_contest_book_move_to_search_result(
    const GGS_Board &ggs_board,
    const GGS_Contest_Book_Move_Table &contest_book_moves,
    Search_result *search_result,
    Options *options
) {
    if (!options->contest_book) {
        return;
    }
    const int contest_book_policy = ggs_get_contest_book_move(contest_book_moves, ggs_board.board, options);
    const int contest_book_weight = ggs_get_contest_book_move_weight(contest_book_moves, ggs_board.board, options);
    if (
        contest_book_policy == search_result->policy ||
        (!ggs_should_play_contest_book_move(ggs_board.board, contest_book_policy, contest_book_weight) && !ggs_should_override_with_contest_book_move(ggs_board.board, contest_book_policy, contest_book_weight, *search_result))
    ) {
        return;
    }
#if IS_GGS_TOURNAMENT
    ggs_print_info(
        "search contest book override game " + ggs_board.game_id +
        " discs " + std::to_string(ggs_board.board.n_discs()) +
        " from " + ggs_policy_to_text(search_result->policy) +
        " to " + ggs_policy_to_text(contest_book_policy) +
        " value " + std::to_string(search_result->value) +
        " depth " + std::to_string(search_result->depth) +
        "@" + probability_to_str(search_result->probability) + "%" +
        " bookx" + std::to_string(contest_book_weight),
        options
    );
#else
    if (options->show_log) {
        std::cerr << "ggs late contest book overrides search " << idx_to_coord(search_result->policy) << " -> " << idx_to_coord(contest_book_policy)
                  << " value " << search_result->value << " depth " << search_result->depth << "@" << search_result->probability << "%"
                  << " " << ggs_board.board.to_str() << std::endl;
    }
#endif
    *search_result = ggs_contest_book_search_result(ggs_board.board, contest_book_policy);
}

void ggs_record_contest_book_move(GGS_Contest_Book_Move_Table *contest_book_moves, const Board &board, int policy, int weight, const Options *options) {
    if (!options->contest_book) {
        return;
    }
    if (!ggs_is_legal_move(board, policy)) {
        return;
    }
    if (weight <= 0) {
        return;
    }
    std::string key = ggs_contest_book_move_key(board);
    auto it = contest_book_moves->find(key);
    if (it == contest_book_moves->end()) {
        (*contest_book_moves)[key] = GGS_Contest_Book_Move(policy, weight);
        return;
    }
    if (it->second.policy == policy) {
        it->second.count += weight;
    } else if (it->second.count < weight) {
        it->second = GGS_Contest_Book_Move(policy, weight - it->second.count);
    } else if (it->second.count == weight) {
        contest_book_moves->erase(it);
    } else {
        it->second.count -= weight;
    }
    if (contest_book_moves->size() > 65536) {
        contest_book_moves->clear();
    }
}

void ggs_record_opponent_contest_book_move(
    GGS_Contest_Book_Move_Table *contest_book_moves,
    GGS_Board ggs_boards[][HW2 + 1],
    const GGS_Board &ggs_board,
    Options *options
) {
    if (!options->contest_book) {
        return;
    }
    if (!ggs_board.is_synchro || ggs_board.synchro_id < 0 || ggs_board.synchro_id >= 2 || !is_valid_policy(ggs_board.last_move)) {
        return;
    }
    const int last_player = ggs_board.player_to_move == BLACK ? WHITE : BLACK;
    const std::string last_player_name = last_player == BLACK ? ggs_board.player_black : ggs_board.player_white;
    if (last_player_name == options->ggs_username) {
        return;
    }

    const int n_discs = ggs_board.board.n_discs();
    if (n_discs <= 0) {
        return;
    }
    GGS_Board &previous = ggs_boards[ggs_board.synchro_id][n_discs - 1];
    if (!previous.is_valid() || !ggs_is_legal_move(previous.board, ggs_board.last_move)) {
        return;
    }
    Board next = previous.board.copy();
    Flip flip;
    calc_flip(&flip, &next, ggs_board.last_move);
    next.move_board(&flip);
    if (next != ggs_board.board) {
        return;
    }

    ggs_record_contest_book_move(contest_book_moves, previous.board, ggs_board.last_move, GGS_CONTEST_BOOK_LIVE_OPPONENT_WEIGHT, options);
    ggs_print_debug("contest book opponent move " + previous.board.to_str() + " -> " + idx_to_coord(ggs_board.last_move), options);
}

inline bool ggs_line_starts_with(const std::string &line, const std::string &prefix) {
    return line.rfind(prefix, 0) == 0;
}

inline std::string ggs_line_value(const std::string &line, const std::string &prefix) {
    return ggs_line_starts_with(line, prefix) ? line.substr(prefix.size()) : "";
}

// The main loop and the search threads both log. Each write opens the file
// in append mode, so without this lock concurrent writes overwrite each other.
std::mutex ggs_log_mutex;

inline void ggs_write_log_lines(const std::string &prefix, const std::string &str, Options *options) {
    if (!options->ggs_log_to_file) {
        return;
    }
    std::lock_guard<std::mutex> lock(ggs_log_mutex);
    std::ofstream ofs(options->ggs_log_file, std::ios::app);
    if (!ofs) {
        return;
    }
    std::stringstream ss(str);
    std::string line;
    while (std::getline(ss, line, '\n')) {
        ofs << prefix << line << std::endl;
    }
}

inline bool ggs_verbose_log(const Options *options) {
    return options->show_log;
}

inline void ggs_print_colored_lines(const std::string &prefix, const std::string &str, Options *options, const std::string &color) {
    std::stringstream ss(str);
    std::string line;
    std::lock_guard<std::mutex> lock(ggs_log_mutex);
    std::ofstream ofs;
    if (options->ggs_log_to_file) {
        ofs.open(options->ggs_log_file, std::ios::app);
    }
    std::cout << color;
    while (std::getline(ss, line, '\n')) {
        std::cout << prefix << line << std::endl;
        if (options->ggs_log_to_file) {
            ofs << prefix << line << std::endl;
        }
    }
    std::cout << "\033[0m";
    if (options->ggs_log_to_file) {
        ofs.close();
    }
}

int ggs_load_contest_book_moves_from_game_log_file(GGS_Contest_Book_Move_Table *contest_book_moves, const std::filesystem::path &path, Options *options) {
    if (!options->contest_book) {
        return 0;
    }
    std::ifstream ifs(path);
    if (!ifs) {
        return 0;
    }

    std::string line;
    std::string black;
    std::string white;
    std::string initial_board;
    std::string transcript;
    int black_score = SCORE_UNDEFINED;
    while (std::getline(ifs, line)) {
        if (ggs_line_starts_with(line, "black: ")) {
            black = ggs_line_value(line, "black: ");
        } else if (ggs_line_starts_with(line, "white: ")) {
            white = ggs_line_value(line, "white: ");
        } else if (ggs_line_starts_with(line, "initial board: ")) {
            initial_board = ggs_line_value(line, "initial board: ");
        } else if (ggs_line_starts_with(line, "transcript: ")) {
            transcript = ggs_line_value(line, "transcript: ");
        } else if (ggs_line_starts_with(line, "black's score: ")) {
            try {
                black_score = std::stoi(ggs_line_value(line, "black's score: "));
            } catch (const std::exception&) {
                black_score = SCORE_UNDEFINED;
            }
        }
    }

    if (
        black_score == -99 ||
        black_score == SCORE_UNDEFINED ||
        initial_board.size() < HW2 + 2 ||
        transcript.size() < 2 ||
        (black != options->ggs_username && white != options->ggs_username)
    ) {
        return 0;
    }

    #if !IS_GGS_TOURNAMENT
        if (black_score == 0) {
            return 0;
        }
    #endif
    const int winner_player = black_score > 0 ? BLACK : WHITE;
    Board board(initial_board);
    int player_to_move = initial_board[initial_board.size() - 1] == 'O' ? WHITE : BLACK;
    int n_registered = 0;
    for (size_t i = 0; i + 1 < transcript.size(); i += 2) {
        uint64_t legal = board.get_legal();
        if (legal == 0ULL) {
            board.pass();
            player_to_move ^= 1;
            legal = board.get_legal();
            if (legal == 0ULL) {
                break;
            }
        }

        const int policy = get_coord_from_chars(transcript[i], transcript[i + 1]);
        if (!is_valid_policy(policy) || !(legal & (1ULL << policy))) {
            break;
        }

#if IS_GGS_TOURNAMENT
        const std::string move_player_name = player_to_move == BLACK ? black : white;
        const bool mover_did_not_lose = player_to_move == BLACK ? black_score >= 0 : black_score <= 0;
        if (move_player_name != options->ggs_username && mover_did_not_lose) {
            ggs_record_contest_book_move(contest_book_moves, board, policy, GGS_CONTEST_BOOK_GAME_LOG_WEIGHT, options);
            n_registered += GGS_CONTEST_BOOK_GAME_LOG_WEIGHT;
        }
        #else
        if (player_to_move == winner_player) {
            ggs_record_contest_book_move(contest_book_moves, board, policy, GGS_CONTEST_BOOK_GAME_LOG_WEIGHT, options);
            n_registered += GGS_CONTEST_BOOK_GAME_LOG_WEIGHT;
        }
        #endif

        Flip flip;
        calc_flip(&flip, &board, policy);
        board.move_board(&flip);
        player_to_move ^= 1;
    }
    return n_registered;
}

void ggs_load_contest_book_moves_from_game_logs(GGS_Contest_Book_Move_Table *contest_book_moves, Options *options) {
    if (!options->contest_book || !options->ggs_game_log_to_file || options->ggs_game_log_dir.empty()) {
        return;
    }
    int n_files = 0;
    int n_registered_weight = 0;
    try {
        std::filesystem::path dir(options->ggs_game_log_dir);
        if (!std::filesystem::exists(dir)) {
            return;
        }
        struct Game_Log_File {
            std::filesystem::path path;
            std::filesystem::file_time_type write_time;
        };
        std::vector<Game_Log_File> game_log_files;
        for (const std::filesystem::directory_entry &entry: std::filesystem::directory_iterator(dir)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".txt") {
                continue;
            }
            game_log_files.push_back(Game_Log_File{entry.path(), entry.last_write_time()});
        }
        std::sort(game_log_files.begin(), game_log_files.end(), [](const Game_Log_File &a, const Game_Log_File &b) {
            return a.write_time > b.write_time;
        });
#if IS_GGS_TOURNAMENT
        if (game_log_files.size() > GGS_CONTEST_BOOK_GAME_LOG_MAX_FILES) {
            game_log_files.resize(GGS_CONTEST_BOOK_GAME_LOG_MAX_FILES);
        }
#endif
        for (const Game_Log_File &entry: game_log_files) {
            ++n_files;
            n_registered_weight += ggs_load_contest_book_moves_from_game_log_file(contest_book_moves, entry.path, options);
        }
    } catch (const std::exception &e) {
        #if IS_GGS_TOURNAMENT
        if (options->show_log) {
            std::cerr << "ggs failed to load contest book moves: " << e.what() << std::endl;
        }
        #else
        ggs_print_info(std::string("failed to load contest book moves: ") + e.what(), options);
        #endif
        return;
    }
    #if IS_GGS_TOURNAMENT
    if (options->show_log) {
        ggs_print_info("loaded contest book opponent moves files " + std::to_string(n_files) + " moves " + std::to_string(n_registered_weight) + " boards " + std::to_string(contest_book_moves->size()), options);
    }
    #else
    ggs_print_info("loaded contest book moves files " + std::to_string(n_files) + " moves " + std::to_string(n_registered_weight) + " boards " + std::to_string(contest_book_moves->size()), options);
    #endif
}

void ggs_print_send(std::string str, Options *options) { // cyan
    ggs_print_colored_lines(GGS_SEND_HEADER, str, options, "\033[36m");
}

void ggs_print_receive(std::string str, Options *options) { // green
    ggs_print_colored_lines(GGS_REPLY_HEADER, str, options, "\033[32m");
}

void ggs_print_info(std::string str, Options *options) { // yellow
    ggs_print_colored_lines(GGS_INFO_HEADER, str, options, "\033[33m");
}

// Search diagnostics go to the search log (std::cerr) next to the searches
// they describe, not to the GGS log and console. The search progress lines
// stay on the GGS side on purpose. One write per line keeps a line whole.
std::mutex ggs_search_log_mutex;

void ggs_print_search_log(const std::string &str, Options *options) {
    if (!ggs_engine_show_log(options)) {
        return;
    }
    std::lock_guard<std::mutex> lock(ggs_search_log_mutex);
    std::cerr << (str + "\n") << std::flush;
}

void ggs_report_error(std::string str, Options *options) {
    std::cout << "[ERROR] " << str << std::endl;
    ggs_write_log_lines(GGS_INFO_HEADER, "[ERROR] " + str, options);
}

void ggs_print_debug(std::string str, Options *options) {
    if (ggs_verbose_log(options)) {
        ggs_print_info(str, options);
    }
}

int ggs_send_raw(SOCKET &sock, const char *data, int len) {
    int sent_total = 0;
    while (sent_total < len) {
        int sent = send(sock, data + sent_total, len - sent_total, 0);
        if (sent == SOCKET_ERROR) {
            std::cerr << "Send failed. Error Code: " << WSAGetLastError() << std::endl;
            return 1;
        }
        if (sent == 0) {
            std::cerr << "Send failed. Socket sent 0 bytes." << std::endl;
            return 1;
        }
        sent_total += sent;
    }
    return 0;
}

std::string ggs_normalize_telnet_newlines(const std::string &msg) {
    std::string res;
    res.reserve(msg.size() + 8);
    for (size_t i = 0; i < msg.size(); ++i) {
        if (msg[i] == '\n' && (i == 0 || msg[i - 1] != '\r')) {
            res += "\r\n";
        } else {
            res += msg[i];
        }
    }
    return res;
}

inline bool ggs_accept_telnet_server_option(unsigned char option) {
    return option == TELNET_ECHO || option == TELNET_SUPPRESS_GO_AHEAD;
}

inline bool ggs_accept_telnet_client_option(unsigned char option) {
    return option == TELNET_SUPPRESS_GO_AHEAD;
}

void ggs_send_telnet_negotiation(SOCKET &sock, unsigned char command, unsigned char option) {
    unsigned char reply_command = TELNET_DONT;
    if (command == TELNET_WILL) {
        reply_command = ggs_accept_telnet_server_option(option) ? TELNET_DO : TELNET_DONT;
    } else if (command == TELNET_DO) {
        reply_command = ggs_accept_telnet_client_option(option) ? TELNET_WILL : TELNET_WONT;
    } else {
        return;
    }
    const unsigned char reply[3] = {TELNET_IAC, reply_command, option};
    ggs_send_raw(sock, reinterpret_cast<const char*>(reply), 3);
}

std::string ggs_telnet_command_name(unsigned char command) {
    switch (command) {
        case TELNET_WILL:
            return "WILL";
        case TELNET_WONT:
            return "WONT";
        case TELNET_DO:
            return "DO";
        case TELNET_DONT:
            return "DONT";
        default:
            return std::to_string(command);
    }
}

std::string ggs_sockaddr_to_text(const sockaddr *addr, int addr_len) {
    char host[NI_MAXHOST];
    char service[NI_MAXSERV];
    if (getnameinfo(addr, addr_len, host, sizeof(host), service, sizeof(service), NI_NUMERICHOST | NI_NUMERICSERV) != 0) {
        return "(unknown)";
    }
    return std::string(host) + ":" + service;
}

std::string ggs_filter_telnet_control(SOCKET &sock, const char *data, int len, Options *options) {
    enum Telnet_State {
        TELNET_STATE_DATA,
        TELNET_STATE_IAC,
        TELNET_STATE_OPTION,
        TELNET_STATE_SUBNEGOTIATION,
        TELNET_STATE_SUBNEGOTIATION_IAC
    };
    static Telnet_State state = TELNET_STATE_DATA;
    static unsigned char option_command = 0;
    std::string text;
    text.reserve(len);

    for (int i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(data[i]);
        switch (state) {
            case TELNET_STATE_DATA:
                if (c == TELNET_IAC) {
                    state = TELNET_STATE_IAC;
                } else {
                    text += static_cast<char>(c);
                }
                break;
            case TELNET_STATE_IAC:
                if (c == TELNET_IAC) {
                    text += static_cast<char>(c);
                    state = TELNET_STATE_DATA;
                } else if (c == TELNET_WILL || c == TELNET_WONT || c == TELNET_DO || c == TELNET_DONT) {
                    option_command = c;
                    state = TELNET_STATE_OPTION;
                } else if (c == TELNET_SB) {
                    state = TELNET_STATE_SUBNEGOTIATION;
                } else {
                    state = TELNET_STATE_DATA;
                }
                break;
            case TELNET_STATE_OPTION:
                if (options->show_log) {
                    ggs_print_debug("telnet recv " + ggs_telnet_command_name(option_command) + " option " + std::to_string(c), options);
                }
                ggs_send_telnet_negotiation(sock, option_command, c);
                state = TELNET_STATE_DATA;
                break;
            case TELNET_STATE_SUBNEGOTIATION:
                if (c == TELNET_IAC) {
                    state = TELNET_STATE_SUBNEGOTIATION_IAC;
                }
                break;
            case TELNET_STATE_SUBNEGOTIATION_IAC:
                state = c == TELNET_SE ? TELNET_STATE_DATA : TELNET_STATE_SUBNEGOTIATION;
                break;
        }
    }
    return text;
}

int ggs_connect(WSADATA &wsaData, struct sockaddr_in &server, SOCKET &sock, Options *options) {
    sock = INVALID_SOCKET;
    ggs_print_debug("winsock startup", options);
    if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
        std::cerr << "Failed to initialize Winsock. Error Code: " << WSAGetLastError() << std::endl;
        return 1;
    }

    const char* hostname = ggs_target_host();
    const std::string port = std::to_string(ggs_target_port());
    ggs_print_debug("resolving " + std::string(hostname) + ":" + port, options);
    struct addrinfo hints;
    struct addrinfo *result = nullptr;
    ZeroMemory(&hints, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    const int resolve_error = getaddrinfo(hostname, port.c_str(), &hints, &result);
    if (resolve_error != 0) {
        std::cerr << "Failed to resolve hostname. Error Code: " << resolve_error << std::endl;
        WSACleanup();
        return 1;
    }
    ggs_print_debug("resolved " + std::string(hostname), options);

    ZeroMemory(&server, sizeof(server));
    for (struct addrinfo *addr = result; addr != nullptr; addr = addr->ai_next) {
        ggs_print_debug("connecting to " + ggs_sockaddr_to_text(addr->ai_addr, static_cast<int>(addr->ai_addrlen)), options);
        SOCKET candidate = socket(addr->ai_family, addr->ai_socktype, addr->ai_protocol);
        if (candidate == INVALID_SOCKET) {
            std::cerr << "Could not create socket. Error Code: " << WSAGetLastError() << std::endl;
            continue;
        }

        if (addr->ai_family == AF_INET && addr->ai_addrlen <= sizeof(server)) {
            memcpy(&server, addr->ai_addr, addr->ai_addrlen);
        }

        if (connect(candidate, addr->ai_addr, static_cast<int>(addr->ai_addrlen)) == 0) {
            sock = candidate;
            freeaddrinfo(result);
            ggs_print_debug("socket connected", options);
            return 0;
        }

        std::cerr << "Connection attempt failed. Error Code: " << WSAGetLastError() << std::endl;
        closesocket(candidate);
    }

    freeaddrinfo(result);
    WSACleanup();
    return 1;
}

void ggs_close(SOCKET &sock) {
    closesocket(sock);
    WSACleanup();
}

int ggs_send_message(SOCKET &sock, std::string msg, Options *options, std::string log_msg = "") {
    const std::string wire_msg = ggs_normalize_telnet_newlines(msg);
    if (ggs_send_raw(sock, wire_msg.c_str(), static_cast<int>(wire_msg.size())) != 0) {
        return 1;
    }
    ggs_print_send(log_msg.empty() ? msg : log_msg, options);
    return 0;
}

inline bool ggs_replies_connection_closed(const std::vector<std::string> &replies) {
    if (replies.empty()) {
        return false;
    }
    constexpr std::string_view token = GGS_CONNECTION_CLOSED_TOKEN;
    return std::find(replies.begin(), replies.end(), token) != replies.end();
}

std::vector<std::string> ggs_extract_ready_messages(std::string *buffer) {
    std::vector<std::string> res;
    size_t ready_pos = buffer->find(GGS_READY);
    while (ready_pos != std::string::npos) {
        res.emplace_back(buffer->substr(0, ready_pos));
        buffer->erase(0, ready_pos + std::string(GGS_READY).size());
        ready_pos = buffer->find(GGS_READY);
    }
    return res;
}

std::string& ggs_receive_buffer() {
    static std::string buffer;
    return buffer;
}

bool ggs_receive_append(SOCKET *sock, Options *options, std::vector<std::string> *res) {
    char server_reply[GGS_RECEIVE_BUFFER_SIZE];
    while (true) {
        int recv_size = recv(*sock, server_reply, GGS_RECEIVE_BUFFER_SIZE - 1, 0);
        if (recv_size == SOCKET_ERROR) {
            const int err = WSAGetLastError();
            if (err == WSAEINTR) {
                continue;
            }
            if (ggs_socket_closing.load()) {
                res->emplace_back(GGS_CONNECTION_CLOSED_TOKEN);
                return false;
            }
            std::cerr << "Recv failed. Error Code: " << err << std::endl;
            res->emplace_back(GGS_CONNECTION_CLOSED_TOKEN);
            return false;
        }
        if (recv_size == 0) {
            if (ggs_socket_closing.load()) {
                res->emplace_back(GGS_CONNECTION_CLOSED_TOKEN);
                return false;
            }
            std::cerr << "GGS connection closed by server." << std::endl;
            res->emplace_back(GGS_CONNECTION_CLOSED_TOKEN);
            return false;
        }

        ggs_print_debug("recv raw bytes " + std::to_string(recv_size), options);
        std::string text = ggs_filter_telnet_control(*sock, server_reply, recv_size, options);
        if (text.empty()) {
            continue;
        }
        ggs_receive_buffer() += text;
        ggs_print_receive(text, options);
        return true;
    }
}

std::vector<std::string> ggs_receive_message(SOCKET *sock, Options *options) {
    std::string &receive_buffer = ggs_receive_buffer();

    std::vector<std::string> res = ggs_extract_ready_messages(&receive_buffer);
    if (!res.empty()) {
        ggs_print_debug("using buffered READY reply count " + std::to_string(res.size()), options);
        return res;
    }

    while (true) {
        if (!ggs_receive_append(sock, options, &res)) {
            return res;
        }
        res = ggs_extract_ready_messages(&receive_buffer);
        if (!res.empty()) {
            ggs_print_debug("received READY reply count " + std::to_string(res.size()), options);
            return res;
        }
    }
}

struct GGS_Received_Messages {
    std::vector<std::string> replies;
    uint64_t received_time;
};

// Stamp the arrival time on the receiver thread so a busy main loop does not shorten the reported move time.
GGS_Received_Messages ggs_receive_message_timed(SOCKET *sock, Options *options) {
    GGS_Received_Messages res;
    res.replies = ggs_receive_message(sock, options);
    res.received_time = tim();
    return res;
}

bool ggs_receive_until_text(SOCKET *sock, Options *options, const std::string &stage, const std::vector<std::string> &markers, std::string *received = nullptr) {
    ggs_print_debug("waiting for " + stage, options);
    std::string &buffer = ggs_receive_buffer();
    std::vector<std::string> res;
    while (true) {
        for (const std::string &marker: markers) {
            const size_t pos = buffer.find(marker);
            if (pos != std::string::npos) {
                const size_t marker_end_pos = pos + marker.size();
                size_t end_pos = buffer.find('\n', marker_end_pos);
                end_pos = end_pos == std::string::npos ? marker_end_pos : end_pos + 1;
                if (received != nullptr) {
                    *received = buffer.substr(0, end_pos);
                }
                buffer.erase(0, end_pos);
                ggs_print_debug("received " + stage, options);
                return true;
            }
        }
        if (!ggs_receive_append(sock, options, &res)) {
            ggs_report_error("GGS connection closed while waiting for " + stage + ".", options);
            return false;
        }
    }
}

bool ggs_receive_required(SOCKET *sock, Options *options, const std::string &stage, std::vector<std::string> *received = nullptr) {
    ggs_print_debug("waiting for " + stage, options);
    std::vector<std::string> replies = ggs_receive_message(sock, options);
    if (received != nullptr) {
        *received = replies;
    }
    if (ggs_replies_connection_closed(replies)) {
        ggs_report_error("GGS connection closed while waiting for " + stage + ".", options);
        return false;
    }
    ggs_print_debug("received " + stage + " replies " + std::to_string(replies.size()), options);
    return true;
}

void ggs_log_server_errors(const std::vector<std::string> &server_replies, Options *options) {
    for (const std::string &server_reply: server_replies) {
        std::stringstream ss(server_reply);
        std::string line;
        while (std::getline(ss, line, '\n')) {
            if (line.find("ERR") != std::string::npos || line.find("+err") != std::string::npos || line.find("-err") != std::string::npos || line.find("/os: error") != std::string::npos || line.find("trust-violation") != std::string::npos) {
                ggs_print_info("server error: " + line, options);
            }
        }
    }
}

std::string ggs_get_os_info(std::string str) {
    std::stringstream ss(str);
    std::string line;
    while (std::getline(ss, line, '\n')) {
        if (line.substr(0, 4) == "/os:") {
            return line;
        }
    }
    return "";
}

// Own the input reader so a disconnected client never waits for console input.
// CancelSynchronousIo also releases a blocked pipe read. Retrying cancellation
// closes the race between checking stop_requested and entering getline.
class GGS_User_Input {
    std::atomic_bool stop_requested{false};
    std::atomic_bool finished{false};
    std::mutex queue_mutex;
    std::deque<std::string> queue;
    std::thread reader;
    HANDLE reader_handle = nullptr;

public:
    GGS_User_Input() {
        std::promise<HANDLE> ready;
        std::future<HANDLE> handle_future = ready.get_future();
        reader = std::thread([this, ready = std::move(ready)]() mutable {
            HANDLE handle = nullptr;
            if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(),
                                 &handle, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
                ready.set_value(nullptr);
                finished.store(true);
                return;
            }
            ready.set_value(handle);
            while (!stop_requested.load()) {
                std::string line;
                if (!std::getline(std::cin, line) || stop_requested.load()) {
                    break;
                }
                std::lock_guard<std::mutex> lock(queue_mutex);
                queue.emplace_back(std::move(line));
            }
            finished.store(true);
        });
        reader_handle = handle_future.get();
        if (!reader_handle) {
            reader.join();
            throw std::runtime_error("Failed to create cancellable GGS input reader");
        }
    }

    GGS_User_Input(const GGS_User_Input&) = delete;
    GGS_User_Input& operator=(const GGS_User_Input&) = delete;

    bool try_pop(std::string *line) {
        std::lock_guard<std::mutex> lock(queue_mutex);
        if (queue.empty()) {
            return false;
        }
        *line = std::move(queue.front());
        queue.pop_front();
        return true;
    }

    void stop() {
        stop_requested.store(true);
        if (!reader.joinable()) {
            return;
        }
        while (!finished.load()) {
            CancelSynchronousIo(reader_handle);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        reader.join();
        CloseHandle(reader_handle);
        reader_handle = nullptr;
    }

    ~GGS_User_Input() {
        stop();
    }
};

// READY can delimit several /os notifications. Keep each board's following
// lines with its own header, and preserve the order of every notification.
std::vector<std::string> ggs_ordered_notifications(const std::vector<std::string> &replies) {
    std::vector<std::string> notifications;
    for (const std::string &reply: replies) {
        std::stringstream stream(reply);
        std::string line;
        std::string notification;
        while (std::getline(stream, line, '\n')) {
            if (line.substr(0, 4) == "/os:" && !notification.empty()) {
                notifications.emplace_back(std::move(notification));
                notification.clear();
            }
            notification += line + "\n";
        }
        if (!notification.empty()) {
            notifications.emplace_back(std::move(notification));
        }
    }
    return notifications;
}

std::string ggs_match_notice_id(const std::string &os_info) {
    const std::vector<std::string> words = split_by_space(os_info);
    if (words.size() >= 4 && (words[1] == "+" || words[1] == "-") && words[2] == "match") {
        return words[3];
    }
    return "";
}

bool ggs_is_match_start(std::string line, std::string username) {
    std::vector<std::string> words = split_by_space(line);
    if (std::find(words.begin(), words.end(), username) != words.end()) {
        if (words.size() >= 3) {
            return words[1] == "+" && words[2] == "match";
        }
    }
    return false;
}

bool ggs_is_match_end(std::string line, std::string username) {
    std::vector<std::string> words = split_by_space(line);
    if (std::find(words.begin(), words.end(), username) != words.end()) {
        if (words.size() >= 3) {
            return words[1] == "-" && words[2] == "match";
        }
    }
    return false;
}

bool ggs_is_board_info(std::string line) {
    std::vector<std::string> words = split_by_space(line);
    if (words.size() >= 2) {
        return words[1] == "update" || words[1] == "join";
    }
    return false;
}

bool ggs_is_game_end(std::string line) {
    std::vector<std::string> words = split_by_space(line);
    return words.size() >= 9 && words[1] == "end";
}

bool ggs_parse_game_end(std::string line, std::string *game_id, std::string *first_player, int *score) {
    std::vector<std::string> words = split_by_space(line);
    if (words.size() < 9 || words[1] != "end") {
        return false;
    }
    try {
        *game_id = words[2];
        *first_player = words[4];
        *score = (int)std::round(std::stod(words.back()));
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

bool ggs_is_match_request(std::string line, std::string username) {
    std::vector<std::string> words = split_by_space(line);
    if (words.size() >= 10) {
        return words[1] == "+" && (words[7] == "R" || words[7] == "S") && (words[4] == username || words[9] == username);
        //return words[1] == "+" && words[7] == "R" && (words[4] == username || words[9] == username);
    }
    return false;
}

std::string ggs_match_request_get_id(std::string line) {
    std::vector<std::string> words = split_by_space(line);
    if (words.size() >= 3) {
        return words[2];
    }
    return "";
}

bool ggs_parse_clock_time_msec(const std::string &str, uint64_t *msec) {
    if (str.empty()) {
        *msec = 0ULL;
        return true;
    }
    std::vector<std::string> parts = split_by_delimiter(str, ":");
    if (parts.empty() || parts.size() > 3) {
        return false;
    }
    uint64_t values[3] = {0ULL, 0ULL, 0ULL};
    try {
        for (int i = 0; i < (int)parts.size(); ++i) {
            if (parts[i].empty()) {
                return false;
            }
            values[3 - parts.size() + i] = (uint64_t)std::stoull(parts[i]);
        }
    } catch (const std::exception&) {
        return false;
    }
    *msec = ((values[0] * 60ULL + values[1]) * 60ULL + values[2]) * 1000ULL;
    return true;
}

bool ggs_parse_clock_segment(
    const std::string &segment,
    uint64_t *time_msec,
    int *n_moves,
    bool *additive_or_loss,
    bool default_additive_or_loss
) {
    std::vector<std::string> parts = split_by_delimiter(segment, ",");
    if (parts.empty() || parts.size() > 2) {
        return false;
    }
    if (!ggs_parse_clock_time_msec(parts[0], time_msec)) {
        return false;
    }
    *additive_or_loss = default_additive_or_loss;
    if (parts.size() == 2) {
        std::string moves = parts[1];
        if (!moves.empty() && (moves[0] == 'N' || moves[0] == 'n')) {
            *additive_or_loss = false;
            moves.erase(0, 1);
        }
        try {
            *n_moves = moves.empty() ? 0 : std::stoi(moves);
        } catch (const std::exception&) {
            return false;
        }
    }
    return true;
}

bool ggs_parse_clock_params(const std::string &clock_str, GGS_Clock_Params *clock) {
    if (clock_str.empty()) {
        return false;
    }
    GGS_Clock_Params parsed;
    std::vector<std::string> segments = split_by_delimiter(clock_str, "/");
    if (segments.empty() || segments.size() > 3) {
        return false;
    }
    if (!ggs_parse_clock_segment(segments[0], &parsed.initial_msec, &parsed.initial_moves, &parsed.initial_loss, true)) {
        return false;
    }
    if (segments.size() >= 2 && !segments[1].empty()) {
        if (!ggs_parse_clock_segment(segments[1], &parsed.increment_msec, &parsed.increment_moves, &parsed.increment_add, true)) {
            return false;
        }
        if (parsed.increment_moves < 1) {
            return false;
        }
    } else if (segments.size() == 2) {
        return false;
    }
    if (segments.size() >= 3) {
        if (!ggs_parse_clock_segment(segments[2], &parsed.extension_msec, &parsed.extension_moves, &parsed.extension_add, true)) {
            return false;
        }
    }
    parsed.initialized = true;
    *clock = parsed;
    return true;
}

bool ggs_parse_board_clock_time_msec(const std::string &segment, uint64_t *msec) {
    const std::string time_part = segment.substr(0, segment.find(','));
    return !time_part.empty() && ggs_parse_clock_time_msec(time_part, msec);
}

bool ggs_parse_board_clock_params(const std::string &clock_str, GGS_Clock_Params *clock) {
    if (clock_str.empty()) {
        return false;
    }
    GGS_Clock_Params parsed;
    std::vector<std::string> segments = split_by_delimiter(clock_str, "/");
    if (segments.empty() || segments.size() > 3) {
        return false;
    }
    if (!ggs_parse_board_clock_time_msec(segments[0], &parsed.initial_msec)) {
        return false;
    }
    if (segments.size() >= 2 && !segments[1].empty()) {
        if (!ggs_parse_board_clock_time_msec(segments[1], &parsed.increment_msec)) {
            return false;
        }
    } else if (segments.size() == 2) {
        return false;
    }
    if (segments.size() >= 3 && !segments[2].empty()) {
        if (!ggs_parse_board_clock_time_msec(segments[2], &parsed.extension_msec)) {
            return false;
        }
    }
    parsed.initialized = true;
    *clock = parsed;
    return true;
}

std::string ggs_clock_summary(const GGS_Clock_Params &clock);

bool ggs_clock_control_params_equal(const GGS_Clock_Params &lhs, const GGS_Clock_Params &rhs) {
    return lhs.initialized == rhs.initialized &&
           lhs.increment_msec == rhs.increment_msec &&
           lhs.extension_msec == rhs.extension_msec &&
           lhs.increment_moves == rhs.increment_moves &&
           lhs.extension_moves == rhs.extension_moves &&
           lhs.increment_add == rhs.increment_add &&
           lhs.extension_add == rhs.extension_add;
}

void ggs_apply_board_clock(GGS_Board *ggs_board, GGS_Clock_Params *clock_params, Options *options) {
    if (ggs_board->clock.initialized) {
        if (!clock_params->initialized || !ggs_clock_control_params_equal(*clock_params, ggs_board->clock)) {
            *clock_params = ggs_board->clock;
            ggs_print_info("ggs clock inferred from board " + ggs_clock_summary(*clock_params), options);
            if (clock_params->extension_msec > 0ULL && clock_params->increment_msec == 0ULL) {
                ggs_print_info("ggs clock note: extension time is not per-move increment", options);
            }
        } else {
            ggs_board->clock = *clock_params;
        }
    } else {
        ggs_board->clock = *clock_params;
    }
}

std::string ggs_clock_summary(const GGS_Clock_Params &clock) {
    if (!clock.initialized) {
        return "uninitialized";
    }
    return "initial " + std::to_string(clock.initial_msec / 1000ULL) +
           "s inc " + std::to_string(clock.increment_msec / 1000ULL) +
           "s/" + std::to_string(clock.increment_moves) +
           (clock.increment_add ? " add" : " bronstein") +
           " ext " + std::to_string(clock.extension_msec / 1000ULL) +
           "s/" + std::to_string(clock.extension_moves) +
           (clock.extension_add ? " add" : " reset");
}

bool ggs_match_request_get_clock(std::string line, const std::string &username, GGS_Clock_Params *clock) {
    std::vector<std::string> words = split_by_space(line);
    if (words.size() < 10) {
        return false;
    }
    std::string clock_str;
    if (words[4] == username && words.size() >= 6) {
        clock_str = words[5];
    } else if (words[9] == username) {
        clock_str = (words.size() >= 11 && words[10].find('/') != std::string::npos) ? words[10] : words[5];
    }
    return ggs_parse_clock_params(clock_str, clock);
}

// Egaroucid plays 8x8 Othello only: [s]8[r<n>][b|w].
// Komi (k), anti (a) and other boards (4-14, octagon 88) are unsupported.
bool ggs_is_supported_match_type(const std::string &type) {
    size_t i = 0;
    if (i < type.size() && std::tolower((unsigned char)type[i]) == 's') { // synchro
        ++i;
    }
    if (i >= type.size() || type[i] != '8') {
        return false;
    }
    ++i;
    if (i < type.size() && std::isdigit((unsigned char)type[i])) { // 88
        return false;
    }
    while (i < type.size()) {
        const char c = std::tolower((unsigned char)type[i++]);
        if (c == 'r') { // random start
            while (i < type.size() && std::isdigit((unsigned char)type[i])) {
                ++i;
            }
        } else if (c != 'b' && c != 'w') { // color preference
            return false;
        }
    }
    return true;
}

// Accept a match request (when can_accept), or decline one from another player whose game type
// Egaroucid cannot play. Returns true if a command was sent.
bool ggs_answer_match_request(const std::string &os_info, bool can_accept, SOCKET &sock, GGS_Clock_Params *clock_params, Options *options) {
    if (!ggs_is_match_request(os_info, options->ggs_username)) {
        return false;
    }
    // /os: + .53 2619.2 egrcd 01:00//00:30 s8r14 R 2639.8 nyanyan
    const std::vector<std::string> words = split_by_space(os_info);
    const std::string request_id = ggs_match_request_get_id(os_info);
    if (request_id.empty()) {
        return false;
    }
    const std::string &match_type = words[6];
    if (!ggs_is_supported_match_type(match_type)) {
        if (words[4] == options->ggs_username) {
            return false;
        }
        ggs_send_message(sock, "ts decline " + request_id + "\n", options);
        ggs_print_info("match request declined " + request_id + " unsupported type " + match_type, options);
        return true;
    }
    if (!can_accept) {
        return false;
    }
    GGS_Clock_Params request_clock;
    if (ggs_match_request_get_clock(os_info, options->ggs_username, &request_clock)) {
        *clock_params = request_clock;
        if (ggs_verbose_log(options)) {
            std::cerr << "ggs clock " << ggs_clock_summary(*clock_params) << std::endl;
            if (clock_params->extension_msec > 0ULL && clock_params->increment_msec == 0ULL) {
                std::cerr << "ggs clock note: extension time is not per-move increment" << std::endl;
            }
        }
    }
    ggs_send_message(sock, "ts accept " + request_id + "\n", options);
    ggs_print_info("match request accepted " + request_id, options);
    return true;
}

void ggs_answer_match_requests(std::vector<std::string> server_replies, SOCKET &sock, GGS_Clock_Params *clock_params, Options *options) {
    if (!options->ggs_accept_request) {
        return;
    }
    for (std::string server_reply: server_replies) {
        if (server_reply.size()) {
            ggs_answer_match_request(ggs_get_os_info(server_reply), true, sock, clock_params, options);
        }
    }
}

bool ggs_is_join_tournament_message(std::string line) {
    // something like "nyanyan: tell /td join .1" or "nyanyan: t /td join .1"
    std::vector<std::string> words = split_by_space(line);
    if (words.size() >= 5) {
        return (words[1] == "tell" || words[1] == "t") && words[2] == "/td" && words[3] == "join";
    }
    return false;
}

std::string ggs_join_tournament_get_cmd(std::string line) {
    // something like "nyanyan: tell /td join .1" or "nyanyan: t /td join .1"
    std::vector<std::string> words = split_by_space(line);
    std::string res = "";
    for (int i = 1; i < 5; ++i) {
        res += words[i];
        res += " ";
    }
    return res;
}

std::string ggs_board_get_id(std::string line) {
    std::vector<std::string> words = split_by_space(line);
    if (words.size() >= 3) {
        return words[2];
    }
    return "";
}

// GGS prints the time left as MM:SS, or HH:MM:SS from one hour on.
uint64_t ggs_parse_remaining_seconds(const std::string &clock_text) {
    std::string main_clock = clock_text.substr(0, clock_text.find(','));
    if (main_clock.empty() || main_clock[0] == '-') {
        return 0ULL;
    }
    if (main_clock[0] == '+') {
        main_clock.erase(main_clock.begin());
    }
    uint64_t msec;
    if (main_clock.empty() || !ggs_parse_clock_time_msec(main_clock, &msec)) {
        return 0ULL;
    }
    return msec / 1000ULL;
}

GGS_Board ggs_get_board(std::string str) {
    GGS_Board res;
    std::string os_info = ggs_get_os_info(str);
    std::vector<std::string> os_info_words = split_by_space(os_info);
    if (os_info_words.size() < 3) {
        std::cerr << "ggs_get_board failed: id invalid" << std::endl;
        return res;
    }
    bool is_join = os_info_words[1] == "join"; // /os: join .4.1 s8r18 K?
    res.game_id = os_info_words[2]; // /os: update .4.1 s8r18 K?
    int game_id_dot_count = 0;
    for (int i = 0; (i = res.game_id.find('.', i)) != std::string::npos; i++) {
        game_id_dot_count++;
    }
    res.is_synchro = game_id_dot_count == 2;
    if (res.is_synchro) {
        std::vector<std::string> ids = split_by_delimiter(res.game_id, ".");
        try {
            res.synchro_id = std::stoi(ids[ids.size() - 1]);
        } catch (const std::invalid_argument& e) {
            std::cerr << "ggs_get_board failed: synchro_id invalid" << std::endl;
            res.synchro_id = -1;
        } catch (const std::out_of_range& e) {
            std::cerr << "ggs_get_board failed: synchro_id out of range" << std::endl;
            res.synchro_id = -1;
        }
    }
    std::string board_str;
    std::stringstream ss(str);
    std::string line;
    int n_board_identifier_found = 0;
    int n_board_identifier_used = 1;
    while (std::getline(ss, line, '\n')) {
        std::vector<std::string> words = split_by_space(line);
        if (!line.empty() && line[0] == '|') {
            if (line.find(" move(s)") != std::string::npos) {
                if (line.substr(0, 10) != "|0 move(s)") { // happens in stored game
                    //std::cout << "stored game" << std::endl;
                    std::string line2;
                    while (line2.substr(0, 10) != "|* to move" && line2.substr(0, 10) != "|O to move") {
                        std::getline(ss, line2, '\n'); // skip starting board
                    }
                }
                continue;
            }
            // board
            if (line.find("A B C D E F G H") != std::string::npos) {
                ++n_board_identifier_found;
                continue;
            }
            if (n_board_identifier_found == 1) { // board info
                std::string board_str_part;
                for (char c : line) {
                    if (c == '-' || c == '*' || c == 'O') {
                        board_str_part += c;
                    }
                }
                board_str += remove_spaces(board_str_part);
                continue;
            }

            // which to move
            if (line.substr(0, 10) == "|* to move") {
                res.player_to_move = BLACK;
                continue;
            } else if (line.substr(0, 10) == "|O to move") {
                res.player_to_move = WHITE;
                continue;
            }

            // last move
            if (!is_join) {
                if (line.substr(0, 2) == "| ") {
                    if (words.size() >= 3) {
                        if (words[1][words[1].size() - 1] == ':' && words[2].size() >= 2) {
                            res.last_move = get_coord_from_chars(words[2][0], words[2][1]);
                            continue;
                        }
                    }
                }
            }

            // users
            if (words.size() >= 4) {
                std::string player_id = words[0].substr(1, words[0].size() - 1);
                uint64_t remaining_seconds = ggs_parse_remaining_seconds(words[3]);
                GGS_Clock_Params board_clock;
                if (ggs_parse_board_clock_params(words[3], &board_clock)) {
                    res.clock = board_clock;
                }
                if (words[2][0] == '*') {
                    res.player_black = player_id;
                    res.remaining_seconds_black = remaining_seconds;
                } else if (words[2][0] == 'O') {
                    res.player_white = player_id;
                    res.remaining_seconds_white = remaining_seconds;
                }
            }
        }
    }
    if (res.player_to_move == BLACK) {
        board_str += " *";
    } else if (res.player_to_move == WHITE) {
        board_str += " O";
    } else {
        return res;
    }
    if (remove_spaces(board_str).size() != HW2 + 1) {
        return res;
    }
    if (!res.board.from_str(board_str)) {
        res.board = Board();
        res.player_to_move = -1;
        return res;
    }

    // std::cerr << "game_id " << res.game_id << std::endl;
    // std::cerr << "is_synchro " << res.is_synchro << std::endl;
    // std::cerr << "synchro_id " << res.synchro_id << std::endl;
    // std::cerr << "black " << res.player_black << " " << res.remaining_seconds_black << std::endl;
    // std::cerr << "white " << res.player_white << " " << res.remaining_seconds_white << std::endl;
    // std::cerr << res.player_to_move << " to move" << std::endl;
    // std::cerr << board_str << std::endl;
    // res.board.print();

    return res;
}

Search_result ggs_search(
    GGS_Board ggs_board,
    Options *options,
    thread_id_t thread_id,
    bool *searching,
    int contest_book_policy,
    int contest_book_weight,
    Search_result ponder_result,
    GGS_Synchro_Time_Context synchro_time_context,
    const Contest_book *contest_book,
    const Contest_root_table *contest_root_table
) {
    Search_result search_result;
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    if (ai_forced_move(ggs_board.board, &search_result)) {
        ggs_log_search_result_summary("forced", ggs_board, search_result, contest_book_policy, contest_book_weight, options);
        return search_result;
    }
#endif
    if (ggs_board.board.get_legal()) {
        Search_progress_scope progress_scope([&](const Search_progress &progress) {
            ggs_print_info("game " + ggs_board.game_id + " " + search_progress_summary(progress), options);
        });
        if (options->contest_book) {
            if (contest_book != nullptr) {
                Search_result contest_book_result;
                if (contest_book->get_search_result(ggs_board.board, &contest_book_result)) {
                    ggs_print_info(
                        "contest book selected " + idx_to_coord(contest_book_result.policy) +
                        " value " + std::to_string(contest_book_result.value) +
                        " boards " + std::to_string(contest_book->size()) +
                        " " + ggs_board.board.to_str(),
                        options
                    );
                    ggs_log_search_result_summary("search contest book", ggs_board, contest_book_result, contest_book_policy, contest_book_weight, options);
                    return contest_book_result;
                }
            }
            if (contest_root_table != nullptr) {
                Search_result contest_root_result;
                if (contest_root_table->get_search_result(ggs_board.board, &contest_root_result)) {
                    ggs_print_info(
                        "contest root table selected " + idx_to_coord(contest_root_result.policy) +
                        " value " + std::to_string(contest_root_result.value) +
                        " roots " + std::to_string(contest_root_table->size()) +
                        " " + ggs_board.board.to_str(),
                        options
                    );
                    ggs_log_search_result_summary("search contest root table", ggs_board, contest_root_result, contest_book_policy, contest_book_weight, options);
                    return contest_root_result;
                }
            }
            if (!ggs_is_usable_ponder_result(ggs_board.board, ponder_result) && ggs_should_play_contest_book_move(ggs_board.board, contest_book_policy, contest_book_weight)) {
                ggs_print_debug("ggs contest book move selected without search " + idx_to_coord(contest_book_policy) + " " + ggs_board.board.to_str(), options);
                search_result = ggs_contest_book_search_result(ggs_board.board, contest_book_policy);
                ggs_log_search_result_summary("search contest book recorded", ggs_board, search_result, contest_book_policy, contest_book_weight, options);
                return search_result;
            }
        }
        if (ggs_is_usable_ponder_result(ggs_board.board, ponder_result)) {
            ggs_print_debug(
                "ggs exact ponder selected " + idx_to_coord(ponder_result.policy) +
                " value " + std::to_string(ponder_result.value) +
                " depth " + std::to_string(ponder_result.depth) + "@100% " +
                ggs_board.board.to_str(),
                options
            );
            ggs_log_search_result_summary("search exact ponder", ggs_board, ponder_result, contest_book_policy, contest_book_weight, options);
            return ponder_result;
        }

        uint64_t remaining_time_msec = 0;
        if (ggs_board.player_to_move == BLACK) {
            remaining_time_msec = ggs_board.remaining_seconds_black * 1000;
        } else {
            remaining_time_msec = ggs_board.remaining_seconds_white * 1000;
        }
        const uint64_t raw_remaining_time_msec = remaining_time_msec;
        const uint64_t safety_margin = ggs_time_safety_margin_msec(raw_remaining_time_msec);
        if (remaining_time_msec > safety_margin) {
            remaining_time_msec -= safety_margin;
        } else {
            remaining_time_msec = std::max<uint64_t>(remaining_time_msec * 0.1, 1ULL);
        }
        remaining_time_msec = ggs_clock_adjusted_time_for_allocation(ggs_board.board, remaining_time_msec, raw_remaining_time_msec, ggs_board.clock);
        AI_Time_Limit_Match_Context ai_match_context;
        if (synchro_time_context.has_pair_result) {
            ai_match_context.has_pair_result = true;
            ai_match_context.pair_value_is_proven = synchro_time_context.pair_value_is_proven;
            ai_match_context.pair_value = synchro_time_context.pair_value;
            ai_match_context.real_remaining_time_msec = remaining_time_msec;
        }
        // // special code for s8r14 5 min
        uint64_t strt = tim();
        // if (ggs_board.board.n_discs() == 14 && remaining_time_msec > 30000) {
        //     std::cerr << "s8r14 first move special selfplay" << std::endl;
        //     bool new_searching = true;
        //     std::future<std::vector<Ponder_elem>> ponder_future = std::async(std::launch::async, ai_ponder, ggs_board.board, true, thread_id, &new_searching);
        //     if (ponder_future.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
        //         new_searching = false;
        //     }
        //     ponder_future.get();
        //     /*
        //     std::vector<Ponder_elem> move_list = ai_get_values(ggs_board.board, true, 4000, thread_id);
        //     double best_value = move_list[0].value;
        //     int n_good_moves = 0;
        //     for (const Ponder_elem &elem: move_list) {
        //         if (elem.value >= best_value - AI_TL_ADDITIONAL_SEARCH_THRESHOLD * 3.0) {
        //             ++n_good_moves;
        //         }
        //     }
        //     if (n_good_moves >= 2) {
        //         ai_additional_selfplay(ggs_board.board, true, move_list, n_good_moves, AI_TL_ADDITIONAL_SEARCH_THRESHOLD * 3.0, 10000, thread_id);
        //     }
        //     */
        //     std::cerr << std::endl;
        // }
        remaining_time_msec = ggs_subtract_elapsed_or_floor(remaining_time_msec, tim() - strt);
#if IS_GGS_TOURNAMENT
        ggs_print_info(
            "search allocation game " + ggs_board.game_id +
            " discs " + std::to_string(ggs_board.board.n_discs()) +
            " raw " + std::to_string(raw_remaining_time_msec) +
            " safety " + std::to_string(safety_margin) +
            " limit " + std::to_string(remaining_time_msec) +
            " inc " + std::to_string(ggs_board.clock.increment_msec) +
            " ext " + std::to_string(ggs_board.clock.extension_msec) +
            (synchro_time_context.has_pair_result ?
                (" pair_value " + std::to_string(synchro_time_context.pair_value) +
                 " pair_proven " + std::to_string(synchro_time_context.pair_value_is_proven ? 1 : 0) +
                 " pair_game " + synchro_time_context.pair_game_id) : ""),
            options
        );
#else
        ggs_print_debug(
            "search allocation game " + ggs_board.game_id +
            " discs " + std::to_string(ggs_board.board.n_discs()) +
            " raw " + std::to_string(raw_remaining_time_msec) +
            " safety " + std::to_string(safety_margin) +
            " limit " + std::to_string(remaining_time_msec) +
            " inc " + std::to_string(ggs_board.clock.increment_msec) +
            " ext " + std::to_string(ggs_board.clock.extension_msec),
            options
        );
#endif

        if (remaining_time_msec <= 50ULL) {
            search_result = ggs_fallback_search_result(ggs_board.board);
        } else {
            search_result = ai_time_limit(
                ggs_board.board,
                !options->nobook,
                0,
                true,
                ggs_engine_show_log(options),
                remaining_time_msec,
                thread_id,
                searching,
                ai_match_context.has_pair_result ? &ai_match_context : nullptr,
                options->contest_book
            );
            const uint64_t legal = ggs_board.board.get_legal();
            if (options->contest_book && ggs_should_override_with_contest_book_move(ggs_board.board, contest_book_policy, contest_book_weight, search_result)) {
                ggs_print_debug(
                    "ggs contest book overrides search " + idx_to_coord(search_result.policy) + " -> " + idx_to_coord(contest_book_policy) +
                    " value " + std::to_string(search_result.value) +
                    " depth " + std::to_string(search_result.depth) + "@" + probability_to_str(search_result.probability) + "% " +
                    ggs_board.board.to_str(),
                    options
                );
                search_result.policy = contest_book_policy;
                search_result.value = mid_evaluate(&ggs_board.board);
                search_result.depth = 0;
                search_result.probability = 0;
            }
            if (!is_valid_policy(search_result.policy) || !(legal & (1ULL << search_result.policy))) {
                search_result = ggs_fallback_search_result(ggs_board.board);
            }
        }
        ggs_log_search_result_summary("search result", ggs_board, search_result, contest_book_policy, contest_book_weight, options);
    } else { // pass
        search_result.policy = MOVE_PASS;
    }
    return search_result;
}

// Seconds since the board update arrived, as "s.mmm". With "t /os trust +" GGS charges this
// instead of its wall clock unless it is more than 4 seconds shorter, so network lag is not charged.
std::string ggs_move_time_text(const GGS_Board &ggs_board) {
    if (ggs_board.received_time == 0) {
        return "";
    }
    const uint64_t now = tim();
    uint64_t elapsed_msec = now > ggs_board.received_time ? now - ggs_board.received_time : 0ULL;
    elapsed_msec = std::min<uint64_t>(elapsed_msec, 99999000ULL); // GGS rejects moves with time >= 100000 s
    std::string msec_text = std::to_string(elapsed_msec % 1000ULL);
    return std::to_string(elapsed_msec / 1000ULL) + "." + std::string(3 - msec_text.size(), '0') + msec_text;
}

void ggs_send_move(GGS_Board &ggs_board, SOCKET &sock, Search_result search_result, Options *options) {
    std::string move_text;
    std::string eval_text;
    if (search_result.policy == MOVE_PASS) {
        move_text = "pa";
    } else {
        move_text = idx_to_coord(search_result.policy);
        eval_text = std::to_string(search_result.value);
    }
    const std::string time_text = ggs_move_time_text(ggs_board);
    std::string ggs_move_cmd = "t /os play " + ggs_board.game_id + " " + move_text; // <move>[/<eval>[/<time>]]
    if (!time_text.empty()) {
        ggs_move_cmd += "/" + eval_text + "/" + time_text;
    } else if (!eval_text.empty()) {
        ggs_move_cmd += "/" + eval_text;
    }
    ggs_send_message(sock, ggs_move_cmd + "\n", options);
    std::string msg = "move sent game " + ggs_board.game_id + " move " + move_text;
    if (!time_text.empty()) {
        msg += " clock " + time_text + "s";
    }
    if (search_result.policy != MOVE_PASS) {
        msg += " value " + std::to_string(search_result.value);
        if (search_result.depth == SEARCH_BOOK) {
            msg += " depth book";
        } else {
            msg += " depth " + std::to_string(search_result.depth) + "@" + probability_to_str(search_result.probability) + "%";
        }
        msg +=
            " time " + std::to_string(search_result.time) + "ms" +
            " nodes " + std::to_string(search_result.nodes) +
            " nps " + std::to_string(search_result.nps);
    }
    ggs_print_info(msg, options);
}

struct GGS_Sent_Move {
    GGS_Board board;
    bool retried;
};

using GGS_Sent_Move_Table = std::unordered_map<std::string, GGS_Sent_Move>; // game id -> move awaiting the server update

void ggs_record_sent_move(GGS_Sent_Move_Table *sent_moves, const GGS_Board &ggs_board) {
    (*sent_moves)[ggs_board.game_id] = GGS_Sent_Move{ggs_board, false};
}

// "/os: error <game id> <reason>" means the server rejected our move and our clock keeps running.
// Answer once with a 1-ply move, without eval and time so that only the move itself can be rejected.
bool ggs_retry_rejected_move(const std::string &line, GGS_Sent_Move_Table *sent_moves, SOCKET &sock, Options *options) {
    std::vector<std::string> words = split_by_space(line);
    if (words.size() < 3 || words[0] != "/os:" || words[1] != "error") {
        return false;
    }
    auto it = sent_moves->find(words[2]);
    if (it == sent_moves->end()) {
        return false;
    }
    if (it->second.retried) {
        ggs_print_info("resent move also rejected game " + words[2], options);
        sent_moves->erase(it);
        return false;
    }
    it->second.retried = true;
    Board board = it->second.board.board;
    if (board.is_end()) {
        return false;
    }
    std::string move_text = "pa";
    if (board.get_legal()) {
        Search_result result = ai(board, 1, false, 0, false, false);
        if (!ggs_is_legal_move(board, result.policy)) {
            result = ggs_fallback_search_result(board);
        }
        move_text = idx_to_coord(result.policy);
    }
    ggs_send_message(sock, "t /os play " + words[2] + " " + move_text + "\n", options);
    ggs_print_info("move rejected; resent 1-ply move game " + words[2] + " move " + move_text, options);
    return true;
}

void ggs_launch_ai_search(
    std::future<Search_result> ai_futures[],
    bool ai_searchings[],
    GGS_Board ggs_boards_searching[],
    const GGS_Board &ggs_board,
    int search_slot,
    thread_id_t thread_id,
    const GGS_Contest_Book_Move_Table &contest_book_moves,
    const GGS_Ponder_Result_Table &ponder_results,
    const GGS_Synchro_Search_Record synchro_search_records[],
    const Contest_book *contest_book,
    const Contest_root_table *contest_root_table,
    Options *options
) {
    int contest_book_policy = ggs_get_contest_book_move(contest_book_moves, ggs_board.board, options);
    int contest_book_weight = ggs_get_contest_book_move_weight(contest_book_moves, ggs_board.board, options);
    Search_result ponder_result = ggs_get_ponder_result(ponder_results, ggs_board.board);
    GGS_Synchro_Time_Context synchro_time_context = ggs_make_synchro_time_context(ggs_board, synchro_search_records);
    if (is_valid_policy(contest_book_policy)) {
        ggs_print_debug("contest book recorded move before search " + ggs_board.game_id + " " + idx_to_coord(contest_book_policy), options);
    }
#if !IS_GGS_TOURNAMENT
    if (options->show_log && ggs_is_usable_ponder_result(ggs_board.board, ponder_result)) {
        std::cerr << "exact ponder candidate before search " << ggs_board.game_id << " " << idx_to_coord(ponder_result.policy) << std::endl;
    }
#endif
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    search_cancellation_store(&ai_searchings[search_slot], true);
#else
    ai_searchings[search_slot] = true;
#endif
    ggs_boards_searching[search_slot] = ggs_board;
    ai_futures[search_slot] = std::async(
        std::launch::async,
        ggs_search,
        ggs_board,
        options,
        thread_id,
        &ai_searchings[search_slot],
        contest_book_policy,
        contest_book_weight,
        ponder_result,
        synchro_time_context,
        contest_book,
        contest_root_table
    );
}

int ggs_record_ponder_results(GGS_Ponder_Result_Table *ponder_results, const std::vector<Ponder_elem> &results) {
    int n_recorded = 0;
    for (const Ponder_elem &elem: results) {
        if (
            elem.response_board_key.empty() ||
            !ggs_is_cacheable_ponder_result(elem.response)
        ) {
            continue;
        }
        (*ponder_results)[elem.response_board_key] = elem.response;
        ++n_recorded;
    }
    if (ponder_results->size() > 4096) {
        ponder_results->clear();
    }
    return n_recorded;
}

// What one finished Ponder read, for the "ponder summary" line written when it
// ends and the "ponder check" line written when our next search starts.
struct GGS_Ponder_Child_Log {
    std::string board_key; // child board.to_str(player to move)
    int policy;
    int count;
    int depth;
    uint_fast8_t mpc_level;
    char kind; // m: midgame, e: selective endgame, c: complete
    double value;
};

struct GGS_Ponder_Summary {
    bool valid = false;
    uint64_t sequence = 0; // larger is newer
    std::string game_id;
    int slot = -1;
    uint64_t elapsed = 0;
    int visits = 0;
    std::string root_key; // root board.to_str(player to move)
    std::vector<GGS_Ponder_Child_Log> children; // ai_ponder's order: most visited first
};

struct GGS_Ponder_Target {
    bool active = false;
    std::string game_id;
    Board board;
    int player_to_move = -1;
    uint64_t start_time = 0;
};

struct GGS_Ponder_Log {
    GGS_Ponder_Target targets[2];
    GGS_Ponder_Summary summaries[2];
    uint64_t sequence = 0;
};

inline char ggs_ponder_elem_kind(const Ponder_elem &elem) {
    if (elem.is_complete_search) {
        return 'c';
    }
    return elem.is_endgame_search ? 'e' : 'm';
}

inline std::string ggs_ponder_depth_text(int count, int depth, uint_fast8_t mpc_level) {
    if (count == 0) {
        return "0@0%";
    }
    return std::to_string(depth) + "@" + probability_to_str(SELECTIVITY_PERCENTAGE[mpc_level]) + "%";
}

GGS_Ponder_Summary ggs_make_ponder_summary(
    const std::string &game_id,
    int slot,
    Board root,
    int player_to_move,
    uint64_t elapsed,
    const std::vector<Ponder_elem> &results
) {
    GGS_Ponder_Summary summary;
    summary.valid = true;
    summary.game_id = game_id;
    summary.slot = slot;
    summary.elapsed = elapsed;
    summary.root_key = root.to_str(player_to_move);
    if (root.get_legal() == 0ULL) { // ai_ponder passes and ponders the other side's moves
        root.pass();
        player_to_move ^= 1;
    }
    for (const Ponder_elem &elem: results) {
        Board child = root.copy();
        Flip flip = elem.flip;
        child.move_board(&flip);
        GGS_Ponder_Child_Log child_log;
        child_log.board_key = child.to_str(player_to_move ^ 1);
        child_log.policy = elem.flip.pos;
        child_log.count = elem.count;
        child_log.depth = elem.depth;
        child_log.mpc_level = elem.mpc_level;
        child_log.kind = ggs_ponder_elem_kind(elem);
        child_log.value = elem.value;
        summary.visits += elem.count;
        summary.children.emplace_back(child_log);
    }
    return summary;
}

std::string ggs_ponder_summary_text(const GGS_Ponder_Summary &summary) {
    std::string text =
        "ponder summary game " + summary.game_id +
        " slot " + std::to_string(summary.slot) +
        " elapsed " + std::to_string(summary.elapsed) +
        " visits " + std::to_string(summary.visits) +
        " moves " + std::to_string(summary.children.size()) +
        " root " + summary.root_key +
        " top";
    const size_t n_top = std::min<size_t>(5, summary.children.size());
    for (size_t i = 0; i < n_top; ++i) {
        const GGS_Ponder_Child_Log &child = summary.children[i];
        text +=
            " " + idx_to_coord(child.policy) +
            ":" + std::to_string(child.count) +
            ":" + ggs_ponder_depth_text(child.count, child.depth, child.mpc_level) +
            ":" + std::string(1, child.kind) +
            ":" + (child.count ? to_fixed2_str(child.value) : std::string("nan"));
    }
    return text;
}

// Relates the position of our next search to the newest finished Ponder that
// read it: a child of the Ponder root (the opponent played that move), the
// root itself (identical synchro games), or none. Boards, not game ids, are
// compared because before the games diverge the root lies in the other game.
std::string ggs_ponder_check_text(const GGS_Board &ggs_board, const GGS_Ponder_Summary summaries[], int n_summaries) {
    const std::string key = ggs_board.board.to_str(ggs_board.player_to_move);
    // The board makes the line self-contained in the search log, where no GGS
    // board updates are written.
    const std::string board_text = " board " + key;
    std::string text =
        "ponder check game " + ggs_board.game_id +
        " discs " + std::to_string(ggs_board.board.n_discs()) +
        " relation ";
    std::vector<const GGS_Ponder_Summary*> newest_first;
    for (int i = 0; i < n_summaries; ++i) {
        if (summaries[i].valid) {
            newest_first.emplace_back(&summaries[i]);
        }
    }
    std::sort(newest_first.begin(), newest_first.end(), [](const GGS_Ponder_Summary *a, const GGS_Ponder_Summary *b) {
        return a->sequence > b->sequence;
    });
    for (const GGS_Ponder_Summary *summary: newest_first) {
        for (size_t i = 0; i < summary->children.size(); ++i) {
            const GGS_Ponder_Child_Log &child = summary->children[i];
            if (child.board_key == key) {
                return text +
                    "child rank " + std::to_string(i + 1) + "/" + std::to_string(summary->children.size()) +
                    " visits " + std::to_string(child.count) +
                    " depth " + ggs_ponder_depth_text(child.count, child.depth, child.mpc_level) +
                    " kind " + std::string(1, child.kind) +
                    " elapsed " + std::to_string(summary->elapsed) +
                    " ponder_game " + summary->game_id +
                    board_text;
            }
        }
        if (summary->root_key == key) {
            return text +
                "root visits " + std::to_string(summary->visits) +
                " top " + (summary->children.empty() ? std::string("pa") : idx_to_coord(summary->children.front().policy)) +
                " elapsed " + std::to_string(summary->elapsed) +
                " ponder_game " + summary->game_id +
                board_text;
        }
    }
    return text + "none" + board_text;
}

void ggs_begin_ponder_log(GGS_Ponder_Log *ponder_log, int slot, const GGS_Board &ponder_board) {
    if (ponder_log == nullptr || slot < 0 || slot >= 2) {
        return;
    }
    GGS_Ponder_Target &target = ponder_log->targets[slot];
    target.active = true;
    target.game_id = ponder_board.game_id;
    target.board = ponder_board.board;
    target.player_to_move = ponder_board.player_to_move;
    target.start_time = tim();
}

// Writes the "ponder summary" line for the Ponder that just ended in slot.
void ggs_finish_ponder_log(GGS_Ponder_Log *ponder_log, int slot, const std::vector<std::vector<Ponder_elem>> &results, Options *options) {
    if (ponder_log == nullptr || slot < 0 || slot >= 2) {
        return;
    }
    GGS_Ponder_Target &target = ponder_log->targets[slot];
    if (!target.active || results.empty()) {
        target.active = false;
        return;
    }
    // GGS_N_PONDER_PARALLEL is 1; with more runs, report the one with the most visits.
    const std::vector<Ponder_elem> *best = &results.front();
    int best_visits = -1;
    for (const std::vector<Ponder_elem> &result: results) {
        int visits = 0;
        for (const Ponder_elem &elem: result) {
            visits += elem.count;
        }
        if (visits > best_visits) {
            best_visits = visits;
            best = &result;
        }
    }
    GGS_Ponder_Summary summary = ggs_make_ponder_summary(target.game_id, slot, target.board, target.player_to_move, tim() - target.start_time, *best);
    summary.sequence = ++ponder_log->sequence;
    ponder_log->summaries[slot] = summary;
    target.active = false;
    ggs_print_search_log(ggs_ponder_summary_text(summary), options);
}

void ggs_terminate_ponder(
    std::future<std::vector<Ponder_elem>> ponder_futures[][GGS_N_PONDER_PARALLEL],
    bool ponder_searchings[],
    int synchro_id,
    GGS_Ponder_Result_Table *ponder_results,
    GGS_Ponder_Log *ponder_log,
    Options *options
);

bool ggs_start_ponder(
    std::future<std::vector<Ponder_elem>> ponder_futures[][GGS_N_PONDER_PARALLEL],
    const GGS_Board &ponder_board,
    bool show_log,
    int synchro_id,
    bool ponder_searchings[],
    GGS_Ponder_Result_Table *ponder_results,
    GGS_Ponder_Log *ponder_log,
    Options *options
) {
    if (synchro_id < 0) {
        synchro_id = GGS_NON_SYNCHRO_ID;
    }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    if (search_cancellation_load(&ponder_searchings[synchro_id])) {
#else
    if (ponder_searchings[synchro_id]) {
#endif
        ggs_terminate_ponder(ponder_futures, ponder_searchings, synchro_id, ponder_results, ponder_log, options);
    }
#if EGAROUCID_SKIP_SINGLE_AND_PASS
    // Join the previous task for this slot before skipping the new one.
    if (pop_count_ull(ponder_board.board.get_legal()) <= 1) return false;
#endif
    ggs_begin_ponder_log(ponder_log, synchro_id, ponder_board);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    search_cancellation_store(&ponder_searchings[synchro_id], true);
#else
    ponder_searchings[synchro_id] = true;
#endif
    for (int ponder_i = 0; ponder_i < GGS_N_PONDER_PARALLEL; ++ponder_i) {
        ponder_futures[synchro_id][ponder_i] = std::async(std::launch::async, ai_ponder, ponder_board.board, show_log, synchro_id, &ponder_searchings[synchro_id]); // set ponder
    }
    return true;
}

void ggs_terminate_ponder(
    std::future<std::vector<Ponder_elem>> ponder_futures[][GGS_N_PONDER_PARALLEL],
    bool ponder_searchings[],
    int synchro_id,
    GGS_Ponder_Result_Table *ponder_results,
    GGS_Ponder_Log *ponder_log,
    Options *options
) {
    if (synchro_id < 0) {
        synchro_id = GGS_NON_SYNCHRO_ID;
    }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    search_cancellation_store(&ponder_searchings[synchro_id], false); // terminate ponder
#else
    ponder_searchings[synchro_id] = false; // terminate ponder
#endif
    std::vector<std::vector<Ponder_elem>> results;
    int n_recorded = 0;
    for (int ponder_i = 0; ponder_i < GGS_N_PONDER_PARALLEL; ++ponder_i) {
        if (ponder_futures[synchro_id][ponder_i].valid()) {
            results.emplace_back(ponder_futures[synchro_id][ponder_i].get());
            n_recorded += ggs_record_ponder_results(ponder_results, results.back());
        }
    }
    ggs_finish_ponder_log(ponder_log, synchro_id, results, options);
    #if !IS_GGS_TOURNAMENT
    if (n_recorded > 0 && options->show_log) {
        ggs_print_info("stored exact ponder results " + std::to_string(n_recorded), options);
    }
    #endif
#if !IS_GGS_TOURNAMENT
    for (std::vector<Ponder_elem> result: results) {
        print_ponder_result(result);
    }
#endif
}

bool ggs_has_valid_ponder_future(std::future<std::vector<Ponder_elem>> ponder_futures[][GGS_N_PONDER_PARALLEL], int synchro_id) {
    if (synchro_id < 0) {
        synchro_id = GGS_NON_SYNCHRO_ID;
    }
    for (int ponder_i = 0; ponder_i < GGS_N_PONDER_PARALLEL; ++ponder_i) {
        if (ponder_futures[synchro_id][ponder_i].valid()) {
            return true;
        }
    }
    return false;
}

void ggs_terminate_all_ponders(
    std::future<std::vector<Ponder_elem>> ponder_futures[][GGS_N_PONDER_PARALLEL],
    bool ponder_searchings[],
    GGS_Ponder_Result_Table *ponder_results,
    GGS_Ponder_Log *ponder_log,
    Options *options
) {
    for (int i = 0; i < 2; ++i) {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        if (search_cancellation_load(&ponder_searchings[i]) || ggs_has_valid_ponder_future(ponder_futures, i)) {
#else
        if (ponder_searchings[i] || ggs_has_valid_ponder_future(ponder_futures, i)) {
#endif
            ggs_terminate_ponder(ponder_futures, ponder_searchings, i, ponder_results, ponder_log, options);
        }
    }
}

void ggs_terminate_ponder_if_active(
    std::future<std::vector<Ponder_elem>> ponder_futures[][GGS_N_PONDER_PARALLEL],
    bool ponder_searchings[],
    int synchro_id,
    GGS_Ponder_Result_Table *ponder_results,
    GGS_Ponder_Log *ponder_log,
    Options *options
) {
    if (synchro_id < 0 || synchro_id >= 2) {
        return;
    }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    if (search_cancellation_load(&ponder_searchings[synchro_id]) || ggs_has_valid_ponder_future(ponder_futures, synchro_id)) {
#else
    if (ponder_searchings[synchro_id] || ggs_has_valid_ponder_future(ponder_futures, synchro_id)) {
#endif
        ggs_terminate_ponder(ponder_futures, ponder_searchings, synchro_id, ponder_results, ponder_log, options);
    }
}

bool ggs_any_ai_searching(const bool ai_searchings[]) {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
    return search_cancellation_load(&ai_searchings[0]) || search_cancellation_load(&ai_searchings[1]);
#else
    return ai_searchings[0] || ai_searchings[1];
#endif
}

// Whether launching our search at this disc count stops the ponders of both
// synchro games, not only the ponder of the searched game.
inline bool ggs_search_start_terminates_all_ponders(int n_discs) {
#if IS_GGS_TOURNAMENT
    return n_discs <= GGS_TERMINATE_ALL_PONDERS_MAX_DISCS;
#else
    (void)n_discs;
    return true;
#endif
}

// Chooses the synchro game to ponder when an update says the opponent is to
// move in ggs_board's game. That update arrives when GGS accepts our move, but
// GGS forwards our move to the opponent only after the opponent has moved in
// the other game. Until then the opponent is thinking in the other game, and
// our next search will be there. When that search will stop every ponder
// anyway, ponder the other game instead of the one we just moved in.
// While the two games are still identical, the opponent faces the position we
// just moved from, and if it plays our move, our next position equals the one
// in the game we moved in. Pondering that game then searches our next position
// directly, so keep it.
inline int ggs_synchro_ponder_slot(
    const GGS_Board &ggs_board,
    const GGS_Board ggs_boards[][HW2 + 1],
    const int ggs_boards_n_discs[],
    const bool ai_searchings[],
    const std::string &username
) {
    const int slot = ggs_board.synchro_id;
    if (!ggs_board.is_synchro || slot < 0 || slot >= 2) {
        return slot;
    }
    const int other = slot ^ 1;
    const GGS_Board &other_board = ggs_boards[other][ggs_boards_n_discs[other]];
    Board other_position = other_board.board; // Board::is_end is not const
    if (
        !other_board.is_valid() ||
        ggs_synchro_match_id(other_board.game_id) != ggs_synchro_match_id(ggs_board.game_id) ||
        other_position.is_end() ||
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
        search_cancellation_load(&ai_searchings[other])
#else
        ai_searchings[other]
#endif
    ) {
        return slot;
    }
    const bool our_turn_in_other =
        (other_board.player_black == username && other_board.player_to_move == BLACK) ||
        (other_board.player_white == username && other_board.player_to_move == WHITE);
    if (our_turn_in_other || !ggs_search_start_terminates_all_ponders(other_board.board.n_discs() + 1)) {
        return slot;
    }
    const int n_discs = ggs_board.board.n_discs();
    if (n_discs >= 1) {
        const GGS_Board &previous = ggs_boards[slot][n_discs - 1];
        if (
            previous.is_valid() &&
            previous.game_id == ggs_board.game_id &&
            previous.player_to_move == other_board.player_to_move &&
            previous.board == other_board.board
        ) {
            return slot;
        }
    }
    return other;
}

void ggs_client(Options *options) {
    WSADATA wsaData;
    SOCKET sock = INVALID_SOCKET;
    struct sockaddr_in server;
    ggs_socket_closing.store(false);
    
    // connect to GGS server
    ggs_print_info("GGS client start user " + options->ggs_username + " host " + std::string(ggs_target_host()) + ":" + std::to_string(ggs_target_port()), options);
#if IS_GGS_TOURNAMENT
    transposition_table_auto_reset_importance = false;
    ggs_print_info("disabled TT auto importance reset for GGS tournament", options);
#endif
    if (ggs_connect(wsaData, server, sock, options) != 0) {
        std::cout << "[ERROR] [FATAL] Failed to Connect" << std::endl;
        return;
    }
    ggs_print_info("Connected to server!", options);
    if (!ggs_receive_until_text(&sock, options, "login prompt", {"Enter login"})) {
        ggs_close(sock);
        return;
    }

    // login
    ggs_print_debug("sending username", options);
    if (ggs_send_message(sock, options->ggs_username + "\n", options) != 0 || !ggs_receive_until_text(&sock, options, "password prompt", {"Enter your password"})) {
        ggs_close(sock);
        return;
    }
    ggs_print_debug("sending password", options);
    if (ggs_send_message(sock, options->ggs_password + "\n", options, "<password>\n") != 0 || !ggs_receive_required(&sock, options, "login READY")) {
        ggs_close(sock);
        return;
    }
    ggs_print_info("GGS login completed", options);

    // initialize
    std::vector<std::string> init_replies;
    GGS_Clock_Params ggs_clock_params;
    ggs_print_debug("initializing GGS subscriptions: ms /os", options);
    if (ggs_send_message(sock, "ms /os\n", options) != 0 || !ggs_receive_required(&sock, options, "ms /os response", &init_replies)) {
        ggs_close(sock);
        return;
    }
    ggs_answer_match_requests(init_replies, sock, &ggs_clock_params, options);
    ggs_print_debug("initializing GGS subscriptions: ts client -", options);
    if (ggs_send_message(sock, "ts client -\n", options) != 0 || !ggs_receive_required(&sock, options, "ts client response", &init_replies)) {
        ggs_close(sock);
        return;
    }
    ggs_answer_match_requests(init_replies, sock, &ggs_clock_params, options);
    // trusted clients are charged the time sent with each move instead of the server wall clock
    ggs_print_debug("initializing GGS subscriptions: t /os trust +", options);
    if (ggs_send_message(sock, "t /os trust +\n", options) != 0 || !ggs_receive_required(&sock, options, "t /os trust + response", &init_replies)) {
        ggs_close(sock);
        return;
    }
    ggs_log_server_errors(init_replies, options);
    ggs_answer_match_requests(init_replies, sock, &ggs_clock_params, options);
    ggs_print_info("GGS initialization completed; entering main loop", options);
    
    GGS_User_Input user_input;
    std::future<GGS_Received_Messages> ggs_message_f;
    std::future<Search_result> ai_futures[2];
    bool ai_searchings[2] = {false, false};
    GGS_Board ggs_boards_searching[2];
    GGS_Synchro_Search_Record synchro_search_records[2];
    GGS_Sent_Move_Table sent_moves;
    std::future<std::vector<Ponder_elem>> ponder_futures[2][GGS_N_PONDER_PARALLEL];
    bool ponder_searchings[2] = {false, false};
    GGS_Board ggs_boards[2][HW2 + 1];
    int ggs_boards_n_discs[2] = {0, 0};
    GGS_Contest_Book_Move_Table contest_book_moves;
    GGS_Contest_Book_Move_Table seeded_contest_book_moves;
    GGS_Ponder_Result_Table ponder_results;
    GGS_Ponder_Log ponder_log;
    Contest_book contest_books[2];
    Contest_root_table contest_root_table;
    if (options->contest_book) {
        contest_root_table.init(options->contest_book_dir, ggs_engine_show_log(options));
    }
    auto stop_calculations = [&]() {
        global_searching = false;
        for (int ai_i = 0; ai_i < 2; ++ai_i) {
            if (ai_futures[ai_i].valid()) {
                Search_result discarded_search_result = ai_futures[ai_i].get();
                (void)discarded_search_result;
            }
            for (int ponder_i = 0; ponder_i < GGS_N_PONDER_PARALLEL; ++ponder_i) {
                if (ponder_futures[ai_i][ponder_i].valid()) {
                    std::vector<Ponder_elem> discarded_ponder_result = ponder_futures[ai_i][ponder_i].get();
                    (void)discarded_ponder_result;
                }
            }
        }
    };
    if (options->contest_book) {
        ggs_load_contest_book_moves_from_game_logs(&seeded_contest_book_moves, options);
        contest_book_moves = seeded_contest_book_moves;
    }
    bool match_playing = false;
    std::string active_match_id;
#if IS_GGS_TOURNAMENT
    bool ggs_tt_clean = true;
#endif
    int thread_sizes[2];
    for (int i = 0; i < 2; ++i) {
        thread_sizes[i] = 0;
    }
    bool playing_synchro_game = false;
    bool playing_same_board = true;
#if GGS_USE_PONDER
    // Sets each slot's share of the helper threads for the running searches
    // and ponders. starting_search_slot (-1 for none) counts a search that is
    // about to be launched as running. Returns true when a size changed.
    auto update_thread_sizes = [&](int starting_search_slot) -> bool {
        const bool searchings[2] = {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            search_cancellation_load(&ai_searchings[0]) || starting_search_slot == 0,
#else
            ai_searchings[0] || starting_search_slot == 0,
#endif
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            search_cancellation_load(&ai_searchings[1]) || starting_search_slot == 1
#else
            ai_searchings[1] || starting_search_slot == 1
#endif
        };
        const int thread_sizes_before[2] = {thread_sizes[0], thread_sizes[1]};
        if (playing_synchro_game) {
            int full_threads = thread_pool.size();
            int full_threads_enhanced = full_threads + std::max(1, full_threads / 4);
            int reduced_threads = std::max(1, full_threads / 2);
#if IS_GGS_TOURNAMENT
            int non_prioritized_threads = full_threads >= GGS_NON_PRIORITIZED_MIN_FULL_THREADS ? GGS_NON_PRIORITIZED_THREADS : 0;
#else
            int non_prioritized_threads = full_threads >= GGS_NON_PRIORITIZED_MIN_FULL_THREADS ? GGS_NON_PRIORITIZED_THREADS : 0;
#endif
            non_prioritized_threads = std::clamp(non_prioritized_threads, 0, std::max(0, full_threads - 1));
            int prioritized_threads = full_threads - non_prioritized_threads;
            prioritized_threads = std::min(prioritized_threads, full_threads);
            // int non_prioritized_threads = 1;
            // int prioritized_threads = full_threads - 1;
            // if (playing_same_board) {
            //     if (ai_searchings[0]) { // 0 is searching
            //         if (ai_searchings[1]) { // 1 is searching
            //             // not occurs
            //         } else if (ponder_searchings[1]) { // 1 is pondering
            //             thread_sizes[0] = full_threads; // full threads for 0
            //             thread_sizes[1] = 0; // off 1's ponder
            //         } else { // 1 is waiting
            //             thread_sizes[0] = full_threads; // full threads for 0
            //             thread_sizes[1] = 0; // off 1
            //         }
            //     } else if (ponder_searchings[0]) { // 0 is pondering
            //         if (ai_searchings[1]) { // 1 is searching
            //             thread_sizes[0] = 0; // off 0's ponder
            //             thread_sizes[1] = full_threads; // full threads for 1
            //         } else if (ponder_searchings[1]) { // 1 is pondering
            //             thread_sizes[0] = reduced_threads; // half & half
            //             thread_sizes[1] = reduced_threads; // half & half
            //         } else { // 1 is waiting
            //             thread_sizes[0] = full_threads; // full threads for 0
            //             thread_sizes[1] = 0; // off 1
            //         }
            //     } else { // 0 is waiting
            //         thread_sizes[0] = 0; // off 0
            //         thread_sizes[1] = full_threads; // full threads for 1
            //     }
            // } else {
                if (searchings[0]) { // 0 is searching
                    if (searchings[1]) { // 1 is searching
                        // not occurs
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                    } else if (search_cancellation_load(&ponder_searchings[1])) { // 1 is pondering
#else
                    } else if (ponder_searchings[1]) { // 1 is pondering
#endif
                        thread_sizes[0] = prioritized_threads;
                        thread_sizes[1] = non_prioritized_threads;
                    } else { // 1 is waiting
                        thread_sizes[0] = full_threads;
                        thread_sizes[1] = 0;
                    }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                } else if (search_cancellation_load(&ponder_searchings[0])) { // 0 is pondering
#else
                } else if (ponder_searchings[0]) { // 0 is pondering
#endif
                    if (searchings[1]) { // 1 is searching
                        thread_sizes[0] = non_prioritized_threads;
                        thread_sizes[1] = prioritized_threads;
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                    } else if (search_cancellation_load(&ponder_searchings[1])) { // 1 is pondering
#else
                    } else if (ponder_searchings[1]) { // 1 is pondering
#endif
                        thread_sizes[0] = reduced_threads;
                        thread_sizes[1] = reduced_threads;
                    } else { // 1 is waiting
                        thread_sizes[0] = full_threads;
                        thread_sizes[1] = 0;
                    }
                } else { // 0 is waiting
                    thread_sizes[0] = 0; // off 0
                    thread_sizes[1] = full_threads; // full threads for 1
                }
            // }
        } else {
            thread_sizes[GGS_NON_SYNCHRO_ID] = thread_pool.size(); // full threads for non-synchro game
        }
        // update thread size
        bool changed = false;
        for (int i = 0; i < 2; ++i) {
            if (thread_sizes[i] != thread_sizes_before[i]) {
                thread_pool.set_max_thread_size(i, thread_sizes[i]);
                changed = true;
            }
        }
        return changed;
    };
#endif
    GGS_Match matches[2];
    for (int i = 0; i < 2; ++i) {
        matches[i].init();
    }
    uint64_t last_sent_time = tim();
    while (true) {
        if (tim() - last_sent_time > GGS_SEND_EMPTY_INTERVAL) {
            ggs_send_message(sock, "\n", options);
            last_sent_time = tim();
        }
        // check user input
        std::string input_line;
        if (user_input.try_pop(&input_line)) {
            {
                const std::string &user_input = input_line;
                if (user_input == "quit") {
                    ggs_print_info("stdin command received: quit", options);
                    ggs_print_info("quit requested; closing GGS client", options);
                    ggs_send_message(sock, "quit\n", options);
                    ggs_socket_closing.store(true);
                    shutdown(sock, SD_BOTH);
                    stop_calculations();
                    break;
                } else if (!user_input.empty()) {
                    ggs_print_info("stdin command received: " + user_input, options);
                    ggs_send_message(sock, user_input + "\n", options);
                    ggs_print_info("stdin command forwarded: " + user_input, options);
                    last_sent_time = tim();
                }
            }
        }
        // check server reply
        std::vector<std::string> server_replies;
        uint64_t server_replies_received_time = 0;
        if (ggs_message_f.valid()) {
            if (ggs_message_f.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                GGS_Received_Messages received_messages = ggs_message_f.get();
                server_replies = std::move(received_messages.replies);
                server_replies_received_time = received_messages.received_time;
            }
        } else {
            ggs_message_f = std::async(std::launch::async, ggs_receive_message_timed, &sock, options); // ask ggs message
        }
        if (ggs_replies_connection_closed(server_replies)) {
            ggs_report_error("GGS connection is no longer available. Shutting down GGS client.", options);
            stop_calculations();
            break;
        }
        bool new_calculation_start = false;
        ggs_log_server_errors(server_replies, options);
        for (const std::string &received_reply: ggs_ordered_notifications(server_replies)) {
            const std::vector<std::string> ordered_reply{received_reply};
            // match start
            for (std::string server_reply: ordered_reply) {
                if (server_reply.size()) {
                    std::string os_info = ggs_get_os_info(server_reply);
                    // match start
                    if (ggs_is_match_start(os_info, options->ggs_username)) {
                        ggs_print_info("match start!", options);
                        match_playing = true;
                        active_match_id = ggs_match_notice_id(os_info);
                        playing_same_board = true;
                        sent_moves.clear();
                        for (int i = 0; i < 2; ++i) {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                            search_cancellation_store(&ai_searchings[i], false);
#else
                            ai_searchings[i] = false;
#endif
                            synchro_search_records[i].clear();
                            contest_books[i].clear();
                            ggs_boards_n_discs[i] = 0;
                            for (int n_discs = 0; n_discs <= HW2; ++n_discs) {
                                ggs_boards[i][n_discs] = GGS_Board();
                            }
                        }
                        ggs_terminate_all_ponders(ponder_futures, ponder_searchings, &ponder_results, &ponder_log, options);
                        ponder_log = GGS_Ponder_Log(); // a new match never reuses the last match's Ponder
#if IS_GGS_TOURNAMENT
                        if (!ggs_tt_clean) {
                            transposition_table.init();
                            ggs_print_info("cleared stale TT at match start", options);
                        }
                        ggs_tt_clean = false;
#endif
                        if (options->contest_book) {
                            contest_book_moves = seeded_contest_book_moves;
                            #if IS_GGS_TOURNAMENT
                            ggs_print_info("restored contest book opponent moves boards " + std::to_string(contest_book_moves.size()), options);
                            #else
                            ggs_print_debug("restored contest book moves boards " + std::to_string(contest_book_moves.size()), options);
                            #endif
                        }
                        for (int i = 0; i < 2; ++i) {
                            matches[i].init();
                        }
                    }
                }
            }
            // set board info & update match
            for (std::string server_reply: ordered_reply) {
                if (server_reply.size()) {
                    std::string os_info = ggs_get_os_info(server_reply);
                    if (ggs_is_board_info(os_info)) {
                        GGS_Board ggs_board = ggs_get_board(server_reply);
                        if (ggs_board.is_valid()) {
                            if (ggs_board.player_black == options->ggs_username || ggs_board.player_white == options->ggs_username) { // related to me
                                ggs_apply_board_clock(&ggs_board, &ggs_clock_params, options);
                                #if !IS_GGS_TOURNAMENT
                                ggs_print_info("ggs board synchro id " + std::to_string(ggs_board.synchro_id), options);
                                #endif
                                // set board info
                                if (ggs_board.is_synchro) { // synchro game
                                    int n_discs = ggs_board.board.n_discs();
                                    ggs_boards[ggs_board.synchro_id][n_discs] = ggs_board;
                                    ggs_boards_n_discs[ggs_board.synchro_id] = n_discs;
                                    ggs_record_opponent_contest_book_move(&contest_book_moves, ggs_boards, ggs_board, options);
                                    //std::cerr << "synchro game memo " << "n_discs " << ggs_board.board.n_discs() << " " << ggs_board.board.to_str() << std::endl;
                                }
                                // update match
                                int match_idx = GGS_NON_SYNCHRO_ID;
                                if (ggs_board.is_synchro) {
                                    match_idx = ggs_board.synchro_id;
                                }
                                if (matches[match_idx].is_initialized()) {
                                    matches[match_idx].game_id = ggs_board.game_id;
                                    matches[match_idx].player_black = ggs_board.player_black;
                                    matches[match_idx].player_white = ggs_board.player_white;
                                    matches[match_idx].initial_board = ggs_board.board.to_str(ggs_board.player_to_move);
                                    matches[match_idx].result_black = -99;
                                    matches[match_idx].transcript = "";
                                    contest_books[match_idx].clear();
                                    if (options->contest_book) {
                                        std::filesystem::path contest_book_path = contest_book_path_for_start(options->contest_book_dir, matches[match_idx].initial_board);
                                        contest_books[match_idx].init(contest_book_path.string(), ggs_engine_show_log(options));
                                    }
                                }
                                #if !IS_GGS_TOURNAMENT
                                ggs_print_info("match log received " + std::to_string(match_idx) + " " + std::to_string(ggs_board.last_move) + " " + idx_to_coord(ggs_board.last_move), options);
                                #endif
                                if (is_valid_policy(ggs_board.last_move)) {
                                    matches[match_idx].transcript += idx_to_coord(ggs_board.last_move);
                                    if (
                                        (ggs_board.player_to_move == BLACK && ggs_board.player_black == options->ggs_username) || 
                                        (ggs_board.player_to_move == WHITE && ggs_board.player_white == options->ggs_username)
                                    ) {
                                        #if !IS_GGS_TOURNAMENT
                                        std::cerr << "opponent moved " << idx_to_coord(ggs_board.last_move) << std::endl;
                                        #endif
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // match end
            for (std::string server_reply: ordered_reply) {
                if (server_reply.size()) {
                    std::string os_info = ggs_get_os_info(server_reply);
                    if (ggs_is_game_end(os_info)) {
                        std::string game_id;
                        std::string first_player;
                        int first_player_score;
                        if (ggs_parse_game_end(os_info, &game_id, &first_player, &first_player_score)) {
                            for (int i = 0; i < 2; ++i) {
                                if (!matches[i].is_initialized() && matches[i].game_id == game_id) {
                                    matches[i].result_black = matches[i].player_black == first_player ? first_player_score : -first_player_score;
                                }
                            }
                        }
                    }
                }
            }
            // match end
            for (std::string server_reply: ordered_reply) {
                if (server_reply.size()) {
                    std::string os_info = ggs_get_os_info(server_reply);
                    // match end
                    if (ggs_is_match_end(os_info, options->ggs_username) &&
                        !active_match_id.empty() && ggs_match_notice_id(os_info) == active_match_id) {
                        ggs_print_info("match end!", options);
                        match_playing = false;
                        active_match_id.clear();
                        sent_moves.clear();
                        for (int i = 0; i < 2; ++i) {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                            search_cancellation_store(&ai_searchings[i], false);
#else
                            ai_searchings[i] = false;
#endif
                            synchro_search_records[i].clear();
                        }
                        ggs_terminate_all_ponders(ponder_futures, ponder_searchings, &ponder_results, &ponder_log, options);
                        if (options->ggs_game_log_to_file) {
                            for (int i = 0; i < 2; ++i) {
                                if (!matches[i].is_initialized()) {
                                    std::string datetime = get_current_datetime_for_file();
                                    std::string filename = options->ggs_game_log_dir + "/" + datetime + "_" + matches[i].game_id + ".txt";
                                    std::ofstream ofs(filename, std::ios::app);
                                    if (!ofs) {
                                        ggs_print_info("Can't open gamelog file " + filename, options);
                                    } else {
                                        int black_score = 0;
                                        Board board(matches[i].initial_board);
                                        int player_sgn = matches[i].initial_board[matches[i].initial_board.size() - 1] == 'X' ? 1 : -1;
                                        Flip flip;
                                        for (int j = 0; j < matches[i].transcript.size(); j += 2) {
                                            if (board.get_legal() == 0) {
                                                board.pass();
                                                player_sgn *= -1;
                                            }
                                            int coord = get_coord_from_chars(matches[i].transcript[j], matches[i].transcript[j + 1]);
                                            calc_flip(&flip, &board, coord);
                                            board.move_board(&flip);
                                            player_sgn *= -1;
                                        }
                                        if (board.is_end()) {
                                            matches[i].result_black = player_sgn * board.score_player();
                                        } else if (matches[i].result_black == -99) {
                                            matches[i].result_black = -99;
                                        }
                                        ofs << matches[i].game_id << std::endl;
                                        ofs << "black: " << matches[i].player_black << std::endl;
                                        ofs << "white: " << matches[i].player_white << std::endl;
                                        ofs << "initial board: " << matches[i].initial_board << std::endl;
                                        ofs << "transcript: " << matches[i].transcript << std::endl;
                                        ofs << "black's score: " << matches[i].result_black << std::endl;
                                        ofs.close();
                                    }
                                }
                            }
                        }
                        if (GGS_CLEAR_TT_ON_MATCH_END) {
                            transposition_table.init();
#if IS_GGS_TOURNAMENT
                            ggs_tt_clean = true;
#endif
                            ggs_print_info("cleared TT after match", options);
                        }
                    }
                }
            }
            // receive match request (unsupported types are declined even during a match)
            if (options->ggs_accept_request) {
                for (std::string server_reply: ordered_reply) {
                    if (server_reply.size()) {
                        if (ggs_answer_match_request(ggs_get_os_info(server_reply), !match_playing, sock, &ggs_clock_params, options)) {
                            last_sent_time = tim();
                        }
                    }
                }
            }
            // join tournament
            if (options->ggs_route_join_tournament) {
                for (std::string server_reply: ordered_reply) {
                    if (server_reply.size()) {
                        if (ggs_is_join_tournament_message(server_reply)) {
                            std::string join_tournament_cmd = ggs_join_tournament_get_cmd(server_reply);
                            ggs_send_message(sock, join_tournament_cmd + "\n", options);
                            last_sent_time = tim();
                            ggs_print_info("join tournament " + join_tournament_cmd, options);
                        }
                    }
                }
            }
            // board processing
            for (std::string server_reply: ordered_reply) {
                if (server_reply.size()) {
                    //std::cout << "see " << server_reply << std::endl;
                    std::string os_info = ggs_get_os_info(server_reply);
                    // processing board
                    if (ggs_is_board_info(os_info)) {
                        //std::cout << "getting board info" << std::endl;
                        GGS_Board ggs_board = ggs_get_board(server_reply);
                        ggs_board.received_time = server_replies_received_time;
                        if (ggs_board.is_valid()) {
                            if (ggs_board.player_black == options->ggs_username || ggs_board.player_white == options->ggs_username) { // related to me
                                sent_moves.erase(ggs_board.game_id); // a new position means our last move was accepted
                                ggs_apply_board_clock(&ggs_board, &ggs_clock_params, options);
                                bool need_to_move =
                                    (ggs_board.player_black == options->ggs_username && ggs_board.player_to_move == BLACK) || 
                                    (ggs_board.player_white == options->ggs_username && ggs_board.player_to_move == WHITE);
                                if (ggs_board.is_synchro) { // synchro game
                                    playing_synchro_game = true;
                                    int n_discs = ggs_board.board.n_discs();
                                    if (playing_same_board && (ggs_boards[0][n_discs].board == ggs_boards[1][n_discs].board || ggs_boards_n_discs[ggs_board.synchro_id] != ggs_boards_n_discs[ggs_board.synchro_id ^ 1])) {
                                        // std::string msg = "synchro playing same board or opponent has not played " + ggs_board.board.to_str();
                                        // ggs_print_info(msg);
                                        // playing_same_board = true;
                                    } else {
                                        // std::string msg = "synchro game separated " + ggs_board.board.to_str();
                                        // ggs_print_info(msg);
                                        playing_same_board = false;
                                    }
                                    if (need_to_move) { // Egaroucid should move
                                        if (ggs_search_start_terminates_all_ponders(ggs_board.board.n_discs())) {
                                            ggs_terminate_all_ponders(ponder_futures, ponder_searchings, &ponder_results, &ponder_log, options);
                                        } else {
                                            ggs_terminate_ponder_if_active(ponder_futures, ponder_searchings, ggs_board.synchro_id, &ponder_results, &ponder_log, options);
                                        }
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                                        if (!ggs_board.board.is_end() && !search_cancellation_load(&ai_searchings[ggs_board.synchro_id])) {
#else
                                        if (!ggs_board.board.is_end() && !ai_searchings[ggs_board.synchro_id]) {
#endif
#if GGS_USE_PONDER
                                            const thread_id_t search_thread_id = ggs_board.synchro_id;
                                            // ai_get_values reads the thread budget once when it starts, so
                                            // set it for this search before the search thread starts.
                                            update_thread_sizes(ggs_board.synchro_id);
#else
                                            const thread_id_t search_thread_id = THREAD_ID_NONE;
#endif
                                            ggs_print_search_log(ggs_ponder_check_text(ggs_board, ponder_log.summaries, 2), options);
                                            ggs_launch_ai_search(ai_futures, ai_searchings, ggs_boards_searching, ggs_board, ggs_board.synchro_id, search_thread_id, contest_book_moves, ponder_results, synchro_search_records, &contest_books[ggs_board.synchro_id], &contest_root_table, options);
                                            // ggs_start_ponder(ponder_futures, ggs_board.board, options->show_log, ggs_board.synchro_id, ponder_searchings);
                                            new_calculation_start = true;
                                            std::string msg = "Egaroucid thinking... " + ggs_board.game_id + " " + ggs_board.board.to_str(ggs_board.player_to_move);
                                            ggs_print_info(msg, options);
                                        }
                                    } else { // Opponent's move
#if GGS_USE_PONDER
                                        if (!ggs_any_ai_searching(ai_searchings)) {
                                            const int ponder_slot = ggs_synchro_ponder_slot(ggs_board, ggs_boards, ggs_boards_n_discs, ai_searchings, options->ggs_username);
                                            const bool redirected = ponder_slot != ggs_board.synchro_id;
                                            const GGS_Board ponder_board = redirected ? ggs_boards[ponder_slot][ggs_boards_n_discs[ponder_slot]] : ggs_board;
                                            Board ponder_position = ponder_board.board;
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                                            if (!ponder_position.is_end() && !(redirected && search_cancellation_load(&ponder_searchings[ponder_slot]))) {
#else
                                            if (!ponder_position.is_end() && !(redirected && ponder_searchings[ponder_slot])) {
#endif
                                                if (!ggs_start_ponder(ponder_futures, ponder_board, options->show_log, ponder_slot,
                                                        ponder_searchings, &ponder_results, &ponder_log, options)) continue;
                                                new_calculation_start = true;
                                                if (redirected) {
                                                    ggs_print_info("ponder redirected from " + ggs_board.game_id + " to " + ponder_board.game_id + " where the opponent is thinking", options);
                                                }
                                                std::string msg = "Egaroucid pondering... " + ponder_board.game_id + " " + ponder_board.board.to_str(ponder_board.player_to_move);
                                                ggs_print_info(msg, options);
                                            }
                                        }
#endif
                                    }
                                } else { // non-synchro game
                                    playing_synchro_game = false;
                                    if (need_to_move) { // Egaroucid should move
                                        ggs_terminate_all_ponders(ponder_futures, ponder_searchings, &ponder_results, &ponder_log, options);
                                        if (!ggs_board.board.is_end()) {
                                            ggs_print_search_log(ggs_ponder_check_text(ggs_board, ponder_log.summaries, 2), options);
                                            ggs_launch_ai_search(ai_futures, ai_searchings, ggs_boards_searching, ggs_board, GGS_NON_SYNCHRO_ID, THREAD_ID_NONE, contest_book_moves, ponder_results, synchro_search_records, &contest_books[GGS_NON_SYNCHRO_ID], &contest_root_table, options);
                                            // ggs_start_ponder(ponder_futures, ggs_board.board, options->show_log, GGS_NON_SYNCHRO_ID, ponder_searchings);
                                        }
                                    } else { // Opponent's move
#if GGS_USE_PONDER
                                        if (!ggs_any_ai_searching(ai_searchings) && !ggs_board.board.is_end()) {
                                            ggs_start_ponder(ponder_futures, ggs_board, options->show_log, ggs_board.synchro_id, ponder_searchings, &ponder_results, &ponder_log, options);
                                            // ponder_futures[GGS_NON_SYNCHRO_ID] = std::async(std::launch::async, ai_ponder, ggs_board.board, options->show_log, THREAD_ID_NONE, &ponder_searchings[GGS_NON_SYNCHRO_ID]); // set ponder
                                        }
#endif
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // rejected moves
            for (std::string server_reply: ordered_reply) {
                std::stringstream ss(server_reply);
                std::string line;
                while (std::getline(ss, line, '\n')) {
                    if (ggs_retry_rejected_move(line, &sent_moves, sock, options)) {
                        last_sent_time = tim();
                    }
                }
            }
        }
        if (match_playing) {
            for (int i = 0; i < 2; ++i) {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                if (search_cancellation_load(&ai_searchings[i])) {
#else
                if (ai_searchings[i]) {
#endif
                    if (ai_futures[i].valid()) {
                        if (ai_futures[i].wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                            Search_result search_result = ai_futures[i].get();
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                            search_cancellation_store(&ai_searchings[i], false);
#else
                            ai_searchings[i] = false;
#endif
                            ggs_apply_contest_book_move_to_search_result(ggs_boards_searching[i], contest_book_moves, &search_result, options);
                            ggs_log_search_result_summary(
                                "search ready",
                                ggs_boards_searching[i],
                                search_result,
                                ggs_get_contest_book_move(contest_book_moves, ggs_boards_searching[i].board, options),
                                ggs_get_contest_book_move_weight(contest_book_moves, ggs_boards_searching[i].board, options),
                                options
                            );
                            ggs_store_synchro_search_record(synchro_search_records, ggs_boards_searching[i], search_result);
                            ggs_send_move(ggs_boards_searching[i], sock, search_result, options);
                            ggs_record_sent_move(&sent_moves, ggs_boards_searching[i]);
                            last_sent_time = tim();
                        }
                    }
                }
            }
            for (int i = 0; i < 2; ++i) {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                if (search_cancellation_load(&ponder_searchings[i])) {
#else
                if (ponder_searchings[i]) {
#endif
                    for (int ponder_i = 0; ponder_i < GGS_N_PONDER_PARALLEL; ++ponder_i) {
                        if (ponder_futures[i][ponder_i].valid()) {
                            if (ponder_futures[i][ponder_i].wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                                std::vector<Ponder_elem> ponder_result = ponder_futures[i][ponder_i].get();
                                int n_recorded = ggs_record_ponder_results(&ponder_results, ponder_result);
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
                                search_cancellation_store(&ponder_searchings[i], false);
#else
                                ponder_searchings[i] = false;
#endif
                                ggs_finish_ponder_log(&ponder_log, i, {ponder_result}, options);
                                #if !IS_GGS_TOURNAMENT
                                ggs_print_info("ponder end " + std::to_string(i), options);
                                if (n_recorded > 0) {
                                    ggs_print_info("stored exact ponder results " + std::to_string(n_recorded), options);
                                }
                                #endif
                            }
                        }
                    }
                }
            }
        }
#if GGS_USE_PONDER
        // thread manager
        const bool thread_sizes_changed = update_thread_sizes(-1);
        if (new_calculation_start || thread_sizes_changed) {
#if EGAROUCID_GGS3_ATOMIC_CANCELLATION_ENABLED
            std::string msg = "thread info synchro " + std::to_string(playing_synchro_game) + " same " + std::to_string(playing_same_board) + " ai " + std::to_string(search_cancellation_load(&ai_searchings[0])) + " " + std::to_string(search_cancellation_load(&ai_searchings[1])) + " ponder " + std::to_string(search_cancellation_load(&ponder_searchings[0])) + " " + std::to_string(search_cancellation_load(&ponder_searchings[1])) + " thread size " + std::to_string(thread_sizes[0]) + " " + std::to_string(thread_sizes[1]);
#else
            std::string msg = "thread info synchro " + std::to_string(playing_synchro_game) + " same " + std::to_string(playing_same_board) + " ai " + std::to_string(ai_searchings[0]) + " " + std::to_string(ai_searchings[1]) + " ponder " + std::to_string(ponder_searchings[0]) + " " + std::to_string(ponder_searchings[1]) + " thread size " + std::to_string(thread_sizes[0]) + " " + std::to_string(thread_sizes[1]);
#endif
            ggs_print_info(msg, options);
        }
#endif
    }

    user_input.stop();

    // close connection
    ggs_socket_closing.store(true);
    if (ggs_message_f.valid()) {
        shutdown(sock, SD_BOTH);
        GGS_Received_Messages discarded_replies = ggs_message_f.get();
        (void)discarded_replies;
    }
    ggs_close(sock);
}
