/*
    Egaroucid Project

    @file function.hpp
        Functions about engine
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

#pragma once
#include <iostream>
#include <array>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <string>
#include <cctype>
#include "./../engine/engine_all.hpp"
#include "./../engine/contest_book.hpp"
#include "command.hpp"

#if USE_THREAD_MONITOR
    #include "./../engine/thread_monitor.hpp"
#endif

#define SELF_PLAY_N_TRY 1

bool setboard(Board_info *board, Options *options, State *state, std::string board_str);
Search_result go_noprint(Board_info *board, Options *options, State *state);
void print_search_result_head();
void print_search_result_body(Search_result result, const Options *options, const State *state);
void go(Board_info *board, Options *options, State *state, uint64_t start_time);

bool solve_problems(std::vector<std::string> arg, Options *options, State *state) {
    if (arg.size() < 1) {
        std::cerr << "[ERROR] [FATAL] please input problem file" << std::endl;
        return false;
    }
    std::string file = arg[0];
    std::ifstream ifs(file);
    if (ifs.fail()) {
        std::cerr << "[ERROR] [FATAL] no problem file found" << std::endl;
        return false;
    }
    std::string line;
    Board_info board;
    board.reset();
    print_search_result_head();
    Search_result total;
    total.nodes = 0;
    total.time = 0;
#if EGAROUCID_YBWC_COST_STATS
    ybwc_cost_reset();
    const uint64_t cost_profile_start = ybwc_cost_now();
#endif
    #if EGAROUCID_YBWC_ALL_SPLIT_STATS
        all_split_reset_stats();
    #endif
    #ifdef EGAROUCID_MO_STATS
        mo_stats_reset();
    #endif
    #ifdef EGAROUCID_PV_STATS
        pv_stats_reset();
    #endif
    #ifdef EGAROUCID_NNUE_LAZY_STATS
        nnue_lazy_stats_reset();
    #endif
    #if USE_YBWC_SPLIT_STATISTICS
        ybwc_split_stats_reset();
    #endif
    #if YBWC_IDLE_PROFILE
        ybwc_idle_profile_reset();
        const uint64_t idle_profile_start = tim();
    #endif
    #ifdef EGAROUCID_PV_FEATURES
        pv_features_begin();
    #endif
    size_t line_number = 0;
    while (std::getline(ifs, line)) {
        ++line_number;
        #if defined(EGAROUCID_NNUE_CALL_SAMPLE) && defined(EGAROUCID_NNUE_CALL_SAMPLE_ROOT_ID)
            std::istringstream input(line);
            uint32_t root_id;
            uint64_t budget_ms;
            std::string cells, side, extra;
            if (!(input >> root_id >> budget_ms >> cells >> side) || input >> extra ||
                root_id == 0 || budget_ms == 0 || cells.size() != 64 ||
                cells.find_first_not_of("-XO") != std::string::npos || (side != "X" && side != "O")) {
                std::cerr << "[FATAL] invalid tagged sampling root" << std::endl;
                std::exit(1);
            }
            nnue_call_sample_root_tag.store((uint64_t(root_id) << 32) | std::count(cells.begin(), cells.end(), '-'),
                                            std::memory_order_relaxed);
            options->fixed_move_time_msec = budget_ms;
            line = cells + " " + side;
        #endif
        if (!setboard(&board, options, state, line)) {
            std::cerr << "[ERROR] invalid board at line " << line_number << " in " << file << std::endl;
            return false;
        }
#if EGAROUCID_SKIP_SINGLE_AND_PASS
        if (pop_count_ull(board.board.get_legal()) > 1) transposition_table.init();
#else
        transposition_table.init();
#endif
        #if USE_THREAD_MONITOR
            start_thread_monitor();
        #endif
        Search_result res = go_noprint(&board, options, state);
        #ifdef EGAROUCID_PV_FEATURES
            pv_features_flush();
        #endif
        if (res.policy == MOVE_UNDEFINED) {
            std::cerr << "[ERROR] no move at line " << line_number << " in " << file << std::endl;
            return false;
        }
        print_search_result_body(res, options, state);
        total.nodes += res.nodes;
        total.time += res.time;
    }
    if (ifs.bad()) {
        std::cerr << "[ERROR] failed to read " << file << std::endl;
        return false;
    }
#if EGAROUCID_YBWC_ALL_SPLIT_STATS
    all_split_print_stats();
#endif
    std::cout << "total " << total.nodes << " nodes in " << ((double)total.time / 1000) << "s NPS " << calc_nps(total.nodes, total.time) << std::endl;
#if EGAROUCID_YBWC_COST_STATS
    ybwc_cost_print((ybwc_cost_now() - cost_profile_start) / 1e9, thread_pool.size() + 1);
#endif
    #ifdef EGAROUCID_MO_STATS
        mo_stats_print();
    #endif
    #ifdef EGAROUCID_PV_STATS
        pv_stats_print();
    #endif
    #ifdef EGAROUCID_NNUE_LAZY_STATS
        nnue_lazy_stats_print();
    #endif
    #if YBWC_IDLE_PROFILE
        ybwc_idle_profile_print((double)(tim() - idle_profile_start) / 1000.0, thread_pool.size() + 1);
    #endif
    #if USE_LOCAL_TT_STATISTICS
        local_tt_stats_print();
    #endif
    #if USE_YBWC_SPLIT_STATISTICS
        ybwc_split_stats_print();
    #endif
    return true;
}

/*
    @brief play a transcript (f5d6c3... / F5D6C3...) written in a file

    Spaces and line feed codes in the transcript are removed.

    @param board                board to play on
    @param transcript           transcript
    @return false if the transcript has an invalid move
*/
bool play_transcript_line(Board *board, std::string *transcript) {
    transcript->erase(std::remove_if(transcript->begin(), transcript->end(), ::isspace), transcript->end());
    if (transcript->size() % 2) {
        return false;
    }
    Flip flip;
    for (int i = 0; i < (int)transcript->size(); i += 2) {
        if (!is_coord_like_chars((*transcript)[i], (*transcript)[i + 1])) {
            return false;
        }
        int coord = get_coord_from_chars((*transcript)[i], (*transcript)[i + 1]);
        if ((board->get_legal() & (1ULL << coord)) == 0) {
            return false;
        }
        calc_flip(&flip, board, coord);
        board->move_board(&flip);
        if (board->get_legal() == 0) {
            board->pass();
        }
    }
    return true;
}

bool solve_problems_transcript_parallel(std::vector<std::string> arg, Options *options, State *state) {
    if (arg.size() < 1) {
        std::cerr << "[ERROR] [FATAL] please input problem file" << std::endl;
        return false;
    }
    std::string file = arg[0];
    std::ifstream ifs(file);
    if (ifs.fail()) {
        std::cerr << "[ERROR] [FATAL] no problem file found" << std::endl;
        return false;
    }
    uint64_t strt = tim();
    std::string line;
    std::vector<Board> board_list;
    Board board_start;
    while (std::getline(ifs, line)) {
        board_start.reset();
        if (!play_transcript_line(&board_start, &line)) {
            std::cerr << "[ERROR] invalid transcript at line " << board_list.size() + 1 << " in " << file << std::endl;
            return false;
        }
        board_list.emplace_back(board_start);
    }
    if (ifs.bad()) {
        std::cerr << "[ERROR] failed to read " << file << std::endl;
        return false;
    }
    Search_result result;
    if (thread_pool.size() == 0) {
        for (int i = 0; i < (int)board_list.size(); ++i) {
            result = ai_with_settings(board_list[i], options, false, options->show_log);
            std::cout << board_list[i].to_str() << " " << result.value << std::endl;
        }
    } else {
        int print_task_idx = 0;
        std::vector<std::future<Search_result>> tasks;
        for (Board &board: board_list) {
            bool go_to_next_task = false;
            while (!go_to_next_task) {
                if (thread_pool.get_n_idle() && tasks.size() < board_list.size()) {
                    bool pushed = false;
                    tasks.emplace_back(thread_pool.push(&pushed, std::bind(&ai_with_settings, board, options, false, options->show_log)));
                    if (pushed) {
                        go_to_next_task = true;
                    } else {
                        tasks.pop_back();
                    }
                }
                if (tasks.size() > print_task_idx) {
                    if (tasks[print_task_idx].valid()) {
                        if (tasks[print_task_idx].wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                            result = tasks[print_task_idx].get();
                            std::cout << board_list[print_task_idx].to_str() << " " << result.value << std::endl;
                            ++print_task_idx;
                        }
                    } else {
                        std::cerr << "[ERROR] task not valid" << std::endl;
                        std::exit(1);
                    }
                }
            }
        }
        while (print_task_idx < tasks.size()) {
            if (tasks[print_task_idx].valid()) {
                result = tasks[print_task_idx].get();
                std::cout << board_list[print_task_idx].to_str() << " " << result.value << std::endl;
                ++print_task_idx;
            } else {
                std::cerr << "[ERROR] task not valid" << std::endl;
                std::exit(1);
            }
        }
    }
    std::cerr << "done in " << tim() - strt << " ms" << std::endl;
    return true;
}

void execute_special_tasks(Options options) {
    // move ordering tuning
    #if TUNE_MOVE_ORDERING
        std::cout << "tune move ordering ";
        tune_move_ordering(options.level);
        std::exit(0);
    #endif

    // probcut (midsearch)
    #if TUNE_PROBCUT_MID
        std::cout << "tune probcut (midsearch)" << std::endl;
        get_data_probcut_mid();
        std::exit(0);
    #endif

    // probcut (endsearch)
    #if TUNE_PROBCUT_END
        std::cout << "tune probcut (endsearch)" << std::endl;
        get_data_probcut_end();
        std::exit(0);
    #endif

    // local strategy
    #if TUNE_LOCAL_STRATEGY
        std::cout << "tune local strategy" << std::endl;
        tune_local_strategy();
        std::exit(0);
    #endif

    #if TEST_ENDGAME_ACCURACY
        endgame_accuracy_test();
        std::exit(0);
    #endif
}

bool execute_special_tasks_loop(Board_info *board, State *state, Options *options) {
    uint64_t start_time = tim();
    if (options->mode == MODE_HUMAN_AI && board->player == WHITE && !board->board.is_end()) {
        go(board, options, state, start_time);
        return true;
    } else if (options->mode == MODE_AI_HUMAN && board->player == BLACK && !board->board.is_end()) {
        go(board, options, state, start_time);
        return true;
    } else if (options->mode == MODE_AI_AI && !board->board.is_end()) {
        go(board, options, state, start_time);
        return true;
    }
    return false;
}


// one move of a self play game, for -selfplayggf
struct Self_play_move {
    int policy;
    bool searched; // false: a random move or a move of the given opening
    int value; // search value for the player of this move
    uint64_t time; // search time in milliseconds
};

struct Self_play_result {
    std::string transcript;
    std::vector<Self_play_move> moves; // the moves of transcript (passes are not included)
};

Self_play_result self_play_task(Board board_start, std::string pre_moves_transcript, std::vector<Self_play_move> pre_moves, Options *options, bool use_multi_thread, int n_random_moves_additional, int n_try) {
    Flip flip;
    Search_result result;
    Self_play_result res;
    res.transcript = pre_moves_transcript;
    res.moves = pre_moves;
    for (int j = 0; j < n_random_moves_additional && board_start.check_pass(); ++j) {
        uint64_t legal = board_start.get_legal();
        int random_idx = myrandrange(0, pop_count_ull(legal));
        int t = 0;
        for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
            if (t == random_idx) {
                calc_flip(&flip, &board_start, cell);
                break;
            }
            ++t;
        }
        res.transcript += idx_to_coord(flip.pos);
        res.moves.emplace_back(Self_play_move{flip.pos, false, 0, 0});
        board_start.move_board(&flip);
    }
    std::vector<int> prev_transcript;
    std::vector<Self_play_move> prev_moves;
    for (int i = 0; i < n_try; ++i) {
        Board board = board_start.copy();
        std::vector<int> transcript;
        std::vector<Self_play_move> moves;
        while (board.check_pass()) {
            uint64_t move_strt = tim(); // result.time leaves out the preliminary (clog) search
            result = ai_with_settings(board, options, use_multi_thread, options->show_log);
            uint64_t move_time = tim() - move_strt;
            if (global_searching && is_valid_policy(result.policy)) {
                transcript.emplace_back(result.policy);
                moves.emplace_back(Self_play_move{result.policy, true, result.value, move_time});
                calc_flip(&flip, &board, result.policy);
                board.move_board(&flip);
            } else {
                break;
            }
        }
        if (!global_searching) {
            if (n_try == 1 || i == n_try - 1) {
                prev_transcript.clear();
                for (int &elem: transcript) {
                    prev_transcript.emplace_back(elem);
                }
                prev_moves = moves;
            }
            break;
        }
        bool break_flag = true;
        if (i < n_try - 1) {
            if (prev_transcript.size() != transcript.size()) {
                break_flag = false;
            } else {
                for (int i = 0; i < transcript.size(); ++i) {
                    if (transcript[i] != prev_transcript[i]) {
                        break_flag = false;
                        break;
                    }
                }
            }
        }
        prev_transcript.clear();
        for (int &elem: transcript) {
            prev_transcript.emplace_back(elem);
        }
        prev_moves = moves;
        if (break_flag) {
            break;
        }
    }
    for (int &elem: prev_transcript) {
        res.transcript += idx_to_coord(elem);
    }
    res.moves.insert(res.moves.end(), prev_moves.begin(), prev_moves.end());
    return res;
}

// other threads may still be searching: std::exit would destroy the engine's tables under them
[[noreturn]] void self_play_ggf_fatal(const std::string &msg) {
    std::cerr << "[ERROR] [FATAL] " << msg << std::endl;
    std::_Exit(1);
}

/*
    @brief GGF of a self play game (-selfplayggf)

    A searched move is written as <move>/<value>/<time>: value is the search value for the player of the move,
    time is the search time in seconds. Random moves and moves of the given opening have no value and time.
    Passes are written as PA. RE is the final disc difference for black.
*/
std::string self_play_ggf(Board board, int player, const std::vector<Self_play_move> &moves, const Options *options) {
    std::string board_str;
    for (int cell = HW2_M1; cell >= 0; --cell) { // a1, b1, ..., h8
        uint64_t bit = 1ULL << cell;
        uint64_t black = player == BLACK ? board.player : board.opponent;
        uint64_t white = player == BLACK ? board.opponent : board.player;
        board_str += (black & bit) ? '*' : ((white & bit) ? 'O' : '-');
    }
    std::string start_player = player == BLACK ? "*" : "O";
    std::stringstream moves_ss;
    Flip flip;
    for (const Self_play_move &move: moves) {
        if (board.get_legal() == 0) {
            board.pass();
            if (board.get_legal() == 0) {
                self_play_ggf_fatal("self play GGF: a move after the end of the game");
            }
            moves_ss << (player == BLACK ? "B" : "W") << "[PA]";
            player ^= 1;
        }
        if (!is_valid_policy(move.policy) || (board.get_legal() & (1ULL << move.policy)) == 0) {
            self_play_ggf_fatal("self play GGF: illegal move " + idx_to_coord(move.policy));
        }
        std::string coord = idx_to_coord(move.policy);
        std::transform(coord.begin(), coord.end(), coord.begin(), ::toupper);
        moves_ss << (player == BLACK ? "B[" : "W[") << coord;
        if (move.searched) {
            moves_ss << "/" << move.value << "/" << std::fixed << std::setprecision(2) << (double)move.time / 1000.0;
        }
        moves_ss << "]";
        calc_flip(&flip, &board, move.policy);
        board.move_board(&flip);
        player ^= 1;
    }
    if (!board.is_end()) {
        self_play_ggf_fatal("self play GGF: the game is not finished");
    }
    int black_score = player == BLACK ? board.score_player() : board.score_opponent();
    std::string name = (std::string)"Egaroucid_" + EGAROUCID_ENGINE_VERSION + "_level" + std::to_string(options->level);
    time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm;
    get_localtime(&tm, &now);
    std::stringstream ss;
    ss << "(;GM[Othello]PC[Egaroucid_self_play]DT[" << std::put_time(&tm, "%Y.%m.%d_%H:%M:%S") << "]";
    ss << "PB[" << name << "]PW[" << name << "]";
    ss << "RE[" << (black_score >= 0 ? "+" : "") << black_score << ".000]";
    ss << "TY[8]BO[8 " << board_str << " " << start_player << "]" << moves_ss.str() << ";)";
    return ss.str();
}

// prints a finished self play game: the transcript line, or with -selfplayggf the game in GGF
void print_self_play_game(const std::string &transcript_line, Board board, int player, const std::vector<Self_play_move> &moves, const Options *options) {
    if (options->self_play_ggf) {
        std::cout << self_play_ggf(board, player, moves, options) << std::endl;
    } else {
        std::cout << transcript_line << std::endl;
    }
}

#ifndef NO_BOOK
struct Contest_record_scored_move {
    int policy;
    int value;

    Contest_record_scored_move(int policy_, int value_)
        : policy(policy_), value(value_) {}
};

using Contest_record_score_cache = std::unordered_map<Board, std::vector<Contest_record_scored_move>, Contest_book_hash>;

constexpr int CONTEST_RECORD_LEAF_SEARCH_DEPTH = 30;
constexpr uint_fast8_t CONTEST_RECORD_LEAF_SEARCH_MPC_LEVEL = MPC_999_LEVEL;

struct Contest_record_state {
    Board board;
    std::string transcript;
    int loss_sum;

    Contest_record_state(Board board_, std::string transcript_, int loss_sum_)
        : board(board_), transcript(transcript_), loss_sum(loss_sum_) {}
};

struct Contest_record_leaf {
    Board board;
    std::string transcript;
    int loss_sum;
    int leaf_value;

    Contest_record_leaf(Board board_, std::string transcript_, int loss_sum_, int leaf_value_)
        : board(board_), transcript(transcript_), loss_sum(loss_sum_), leaf_value(leaf_value_) {}
};

struct Contest_record_expand_result {
    std::vector<Contest_record_state> next_states;
    std::vector<Contest_record_leaf> leaves;
};

struct Contest_record_active_search {
    thread_id_t thread_id;
    bool *searching;

    Contest_record_active_search(thread_id_t thread_id_, bool *searching_)
        : thread_id(thread_id_), searching(searching_) {}
};

struct Contest_record_queue {
    std::deque<Contest_record_state> tasks;
    std::unordered_set<std::string> seen_transcripts;
    std::vector<Contest_record_active_search> active_searches;
    std::array<int, THREAD_ID_SIZE> helper_thread_limits;
    std::mutex mtx;
    std::condition_variable cv;
    int active_workers;
    int n_generated;
    int n_records_limit;
    bool stop;

    Contest_record_queue(int n_generated_, int n_records_limit_, std::unordered_set<std::string> seen_transcripts_)
        : tasks(), seen_transcripts(std::move(seen_transcripts_)), active_searches(), helper_thread_limits(), active_workers(0), n_generated(n_generated_), n_records_limit(n_records_limit_), stop(false) {
        helper_thread_limits.fill(THREAD_SIZE_DEFAULT);
    }
};

constexpr int CONTEST_RECORD_THREAD_ID_BASE = 2;

thread_id_t contest_record_thread_id(int worker_idx) {
    return CONTEST_RECORD_THREAD_ID_BASE + worker_idx;
}

struct Contest_record_helper_update {
    thread_id_t thread_id;
    int helper_threads;

    Contest_record_helper_update(thread_id_t thread_id_, int helper_threads_)
        : thread_id(thread_id_), helper_threads(helper_threads_) {}
};

void contest_record_apply_helper_updates(const std::vector<Contest_record_helper_update> &updates) {
    for (const Contest_record_helper_update &update: updates) {
        thread_pool.set_max_thread_size(update.thread_id, update.helper_threads);
    }
}

void contest_record_rebalance_search_helpers_locked(
    Contest_record_queue *queue,
    int n_workers,
    std::vector<Contest_record_helper_update> *updates
) {
    if (queue->stop) {
        return;
    }
    const int active_searches = (int)queue->active_searches.size();
    if (active_searches == 0) {
        return;
    }
    const int pending_tasks = (int)queue->tasks.size();
    const int helper_budget = std::max(0, n_workers - active_searches - pending_tasks);
    const int base_helpers = helper_budget / active_searches;
    const int extra_helpers = helper_budget % active_searches;
    for (int i = 0; i < active_searches; ++i) {
        const thread_id_t active_thread_id = queue->active_searches[i].thread_id;
        const int target_helpers = base_helpers + (i < extra_helpers ? 1 : 0);
        if (queue->helper_thread_limits[active_thread_id] != target_helpers) {
            queue->helper_thread_limits[active_thread_id] = target_helpers;
            updates->emplace_back(active_thread_id, target_helpers);
        }
    }
}

void contest_record_request_stop_locked(
    Contest_record_queue *queue,
    std::vector<Contest_record_helper_update> *updates
) {
    queue->stop = true;
    queue->tasks.clear();
    for (Contest_record_active_search &active_search: queue->active_searches) {
        if (active_search.searching != nullptr) {
            *active_search.searching = false;
        }
        if (active_search.thread_id >= 0 && active_search.thread_id < THREAD_ID_SIZE && queue->helper_thread_limits[active_search.thread_id] != 0) {
            queue->helper_thread_limits[active_search.thread_id] = 0;
            updates->emplace_back(active_search.thread_id, 0);
        }
    }
}

bool contest_record_should_stop(Contest_record_queue *queue) {
    if (queue == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(queue->mtx);
    return queue->stop;
}

bool contest_record_begin_search(Contest_record_queue *queue, int n_workers, thread_id_t thread_id, bool *searching) {
    if (queue == nullptr || n_workers <= 1 || thread_id == THREAD_ID_NONE || searching == nullptr) {
        return false;
    }
    std::vector<Contest_record_helper_update> updates;
    {
        std::lock_guard<std::mutex> lock(queue->mtx);
        if (queue->stop) {
            *searching = false;
            return false;
        }
        auto it = std::find_if(queue->active_searches.begin(), queue->active_searches.end(), [&](const Contest_record_active_search &active_search) {
            return active_search.thread_id == thread_id;
        });
        if (it == queue->active_searches.end()) {
            queue->active_searches.emplace_back(thread_id, searching);
        } else {
            it->searching = searching;
        }
        contest_record_rebalance_search_helpers_locked(queue, n_workers, &updates);
    }
    contest_record_apply_helper_updates(updates);
    return true;
}

void contest_record_end_search(Contest_record_queue *queue, int n_workers, thread_id_t thread_id) {
    if (queue == nullptr || n_workers <= 1 || thread_id == THREAD_ID_NONE) {
        return;
    }
    std::vector<Contest_record_helper_update> updates;
    {
        std::lock_guard<std::mutex> lock(queue->mtx);
        auto it = std::find_if(queue->active_searches.begin(), queue->active_searches.end(), [&](const Contest_record_active_search &active_search) {
            return active_search.thread_id == thread_id;
        });
        if (it != queue->active_searches.end()) {
            queue->active_searches.erase(it);
        }
        if (queue->helper_thread_limits[thread_id] != 0) {
            queue->helper_thread_limits[thread_id] = 0;
            updates.emplace_back(thread_id, 0);
        }
        if (!queue->stop) {
            contest_record_rebalance_search_helpers_locked(queue, n_workers, &updates);
        }
    }
    contest_record_apply_helper_updates(updates);
}

Search_result contest_record_ai_search(
    Board board,
    int level,
    bool use_multi_thread,
    thread_id_t thread_id,
    Contest_record_queue *queue,
    int n_workers
) {
    bool searching = true;
    const bool dynamic_multi_thread = queue != nullptr && n_workers > 1 && thread_id != THREAD_ID_NONE;
    if (dynamic_multi_thread) {
        if (!contest_record_begin_search(queue, n_workers, thread_id, &searching)) {
            return Search_result();
        }
    } else if (contest_record_should_stop(queue)) {
        return Search_result();
    }
    Search_result search_result;
    if (searching) {
        search_result = ai_searching_thread_id(board, level, false, 0, dynamic_multi_thread ? true : use_multi_thread, false, thread_id, &searching);
    }
    if (dynamic_multi_thread) {
        contest_record_end_search(queue, n_workers, thread_id);
    }
    return search_result;
}

Search_result contest_record_tree_search(
    Board board,
    int depth,
    uint_fast8_t mpc_level,
    bool use_multi_thread,
    thread_id_t thread_id,
    Contest_record_queue *queue,
    int n_workers
) {
    bool searching = true;
    const bool dynamic_multi_thread = queue != nullptr && n_workers > 1 && thread_id != THREAD_ID_NONE;
    if (dynamic_multi_thread) {
        if (!contest_record_begin_search(queue, n_workers, thread_id, &searching)) {
            return Search_result();
        }
    } else if (contest_record_should_stop(queue)) {
        return Search_result();
    }
    Search_result search_result;
    if (searching) {
        search_result = tree_search_legal(
            board,
            -SCORE_MAX,
            SCORE_MAX,
            depth,
            mpc_level,
            false,
            board.get_legal(),
            dynamic_multi_thread ? true : use_multi_thread,
            TIME_LIMIT_INF,
            thread_id,
            &searching
        );
    }
    if (dynamic_multi_thread) {
        contest_record_end_search(queue, n_workers, thread_id);
    }
    return search_result;
}

std::vector<Contest_record_scored_move> contest_record_score_moves(
    Board board,
    int level,
    bool use_multi_thread,
    thread_id_t thread_id,
    Contest_record_queue *queue,
    int n_workers,
    const Contest_book *contest_book
) {
    std::vector<Contest_record_scored_move> res;
    uint64_t legal = board.get_legal();
    uint64_t remaining_legal = legal;
    std::unordered_map<int, int> book_values;
    std::vector<int> book_policies;
    Contest_book_entry book_entry;
    if (contest_book != nullptr && contest_book->get(board, &book_entry)) {
        for (const Contest_book_move &move: book_entry.moves) {
            if (is_valid_policy(move.policy) && (remaining_legal & (1ULL << move.policy)) && move.value != SCORE_UNDEFINED) {
                book_values[move.policy] = move.value;
                book_policies.emplace_back(move.policy);
                remaining_legal &= ~(1ULL << move.policy);
            }
        }
        std::sort(book_policies.begin(), book_policies.end(), [&](int a, int b) {
            if (book_values[a] != book_values[b]) {
                return book_values[a] > book_values[b];
            }
            return a < b;
        });
    }
    std::vector<int> policies;
    for (uint_fast8_t cell = first_bit(&remaining_legal); remaining_legal; cell = next_bit(&remaining_legal)) {
        policies.emplace_back((int)cell);
    }
    // Search book gaps first. For book moves, keep the better of the book value and
    // the fresh midgame search value before loss filtering.
    for (int policy: book_policies) {
        policies.emplace_back(policy);
    }

    Flip flip;
    for (int policy: policies) {
        if (contest_record_should_stop(queue)) {
            break;
        }
        calc_flip(&flip, &board, policy);
        board.move_board(&flip);
        Search_result search_result = contest_record_ai_search(board, level, use_multi_thread, thread_id, queue, n_workers);
        int value = search_result.value == SCORE_UNDEFINED ? SCORE_UNDEFINED : -search_result.value;
        auto book_value_it = book_values.find(policy);
        if (book_value_it != book_values.end()) {
            value = value == SCORE_UNDEFINED ? book_value_it->second : std::max(value, book_value_it->second);
        }
        res.emplace_back(policy, value);
        board.undo_board(&flip);
    }
    if (contest_record_should_stop(queue)) {
        return res;
    }
    std::sort(res.begin(), res.end(), [](const Contest_record_scored_move &a, const Contest_record_scored_move &b) {
        if (a.value != b.value) {
            return a.value > b.value;
        }
        return a.policy < b.policy;
    });
    return res;
}

std::vector<Contest_record_scored_move> contest_record_score_moves_cached(
    Board board,
    int level,
    bool use_multi_thread,
    thread_id_t thread_id,
    Contest_record_score_cache *score_cache,
    std::mutex *score_cache_mtx,
    Contest_record_queue *queue,
    int n_workers,
    const Contest_book *contest_book
) {
    {
        std::lock_guard<std::mutex> lock(*score_cache_mtx);
        auto it = score_cache->find(board);
        if (it != score_cache->end()) {
            return it->second;
        }
    }
    std::vector<Contest_record_scored_move> res = contest_record_score_moves(board, level, use_multi_thread, thread_id, queue, n_workers, contest_book);
    if (contest_record_should_stop(queue)) {
        return res;
    }
    {
        std::lock_guard<std::mutex> lock(*score_cache_mtx);
        auto it = score_cache->find(board);
        if (it != score_cache->end()) {
            return it->second;
        }
        (*score_cache)[board] = res;
    }
    return res;
}

int contest_record_leaf_value(Board board, bool use_multi_thread, thread_id_t thread_id, Contest_record_queue *queue, int n_workers) {
    int value_sign = 1;
    if (board.get_legal() == 0ULL) {
        board.pass();
        if (board.get_legal() == 0ULL) {
            return -board.score_player();
        }
        value_sign = -1;
    }
    if (contest_record_should_stop(queue)) {
        return SCORE_UNDEFINED;
    }
    Search_result search_result = contest_record_tree_search(
        board,
        CONTEST_RECORD_LEAF_SEARCH_DEPTH,
        CONTEST_RECORD_LEAF_SEARCH_MPC_LEVEL,
        use_multi_thread,
        thread_id,
        queue,
        n_workers
    );
    if (search_result.value != SCORE_UNDEFINED) {
        return value_sign * search_result.value;
    }
    if (contest_record_should_stop(queue)) {
        return SCORE_UNDEFINED;
    }
    return value_sign * mid_evaluate(&board);
}

bool contest_record_canonical_start(const std::string &raw_board, Board *board, std::string *canonical_board) {
    std::string compact = raw_board;
    compact.erase(std::remove_if(compact.begin(), compact.end(), ::isspace), compact.end());
    if (compact.size() != HW2 + 1) {
        std::cerr << "[ERROR] invalid contest start board length " << compact.size() << std::endl;
        return false;
    }
    if (!board->from_str(raw_board)) {
        return false;
    }
    int player_to_move = BLACK;
    if (is_white_like_char(compact[HW2])) {
        player_to_move = WHITE;
    } else if (!is_black_like_char(compact[HW2])) {
        std::cerr << "[ERROR] invalid contest start player" << std::endl;
        return false;
    }
    *canonical_board = board->to_str(player_to_move);
    return true;
}

void contest_record_write_record(
    std::ofstream &ofs,
    const std::string &initial_board,
    const std::string &transcript,
    Board board,
    int loss_sum,
    int leaf_value,
    int record_idx
) {
    ofs << "record: " << record_idx << '\n';
    ofs << "initial board: " << initial_board << '\n';
    ofs << "transcript: " << transcript << '\n';
    ofs << "leaf board: " << board.to_str() << '\n';
    ofs << "leaf empty: " << (HW2 - board.n_discs()) << '\n';
    ofs << "leaf search depth: " << CONTEST_RECORD_LEAF_SEARCH_DEPTH << '\n';
    ofs << "leaf search selectivity: " << SELECTIVITY_PERCENTAGE[CONTEST_RECORD_LEAF_SEARCH_MPC_LEVEL] << '\n';
    ofs << "leaf value: " << leaf_value << '\n';
    ofs << "loss sum: " << loss_sum << '\n';
    ofs << '\n';
}

std::unordered_set<std::string> contest_record_load_existing_transcripts(
    const std::filesystem::path &out_dir,
    const std::string &initial_board
) {
    std::unordered_set<std::string> transcripts;
    std::error_code ec;
    if (!std::filesystem::is_directory(out_dir, ec)) {
        return transcripts;
    }
    const std::string initial_prefix = "initial board: ";
    const std::string transcript_prefix = "transcript: ";
    for (const std::filesystem::directory_entry &entry: std::filesystem::directory_iterator(out_dir, ec)) {
        if (ec) {
            break;
        }
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry.path().extension() != ".txt") {
            continue;
        }
        std::ifstream ifs(entry.path());
        if (!ifs) {
            continue;
        }
        bool block_matches = false;
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.rfind(initial_prefix, 0) == 0) {
                block_matches = line.substr(initial_prefix.size()) == initial_board;
            } else if (line.rfind(transcript_prefix, 0) == 0) {
                if (block_matches) {
                    transcripts.insert(line.substr(transcript_prefix.size()));
                }
            } else if (line.empty()) {
                block_matches = false;
            }
        }
    }
    return transcripts;
}

Contest_record_expand_result contest_record_expand_state(
    Contest_record_state state,
    Options *options,
    int max_loss_per_move,
    int target_loss_sum,
    int cut_empty,
    Contest_record_score_cache *score_cache,
    std::mutex *score_cache_mtx,
    bool use_multi_thread,
    thread_id_t thread_id,
    Contest_record_queue *queue,
    int n_workers,
    const Contest_book *contest_book
) {
    Contest_record_expand_result result;
    if (contest_record_should_stop(queue)) {
        return result;
    }
    while (HW2 - state.board.n_discs() > cut_empty && state.board.get_legal() == 0ULL && !state.board.is_end()) {
        state.board.pass();
    }
    if (contest_record_should_stop(queue)) {
        return result;
    }
    if (HW2 - state.board.n_discs() <= cut_empty || state.board.is_end()) {
        if (state.loss_sum == target_loss_sum) {
            int leaf_value = contest_record_leaf_value(state.board, use_multi_thread, thread_id, queue, n_workers);
            if (leaf_value == SCORE_UNDEFINED && contest_record_should_stop(queue)) {
                return result;
            }
            result.leaves.emplace_back(
                state.board,
                state.transcript,
                state.loss_sum,
                leaf_value
            );
        }
        return result;
    }

    std::vector<Contest_record_scored_move> scored_moves = contest_record_score_moves_cached(state.board, options->level, use_multi_thread, thread_id, score_cache, score_cache_mtx, queue, n_workers, contest_book);
    if (contest_record_should_stop(queue)) {
        return result;
    }
    if (scored_moves.empty() || scored_moves[0].value == SCORE_UNDEFINED) {
        if (state.loss_sum == target_loss_sum) {
            int leaf_value = contest_record_leaf_value(state.board, use_multi_thread, thread_id, queue, n_workers);
            if (leaf_value == SCORE_UNDEFINED && contest_record_should_stop(queue)) {
                return result;
            }
            result.leaves.emplace_back(
                state.board,
                state.transcript,
                state.loss_sum,
                leaf_value
            );
        }
        return result;
    }

    int best_value = scored_moves[0].value;
    Flip flip;
    for (const Contest_record_scored_move &move: scored_moves) {
        if (contest_record_should_stop(queue)) {
            break;
        }
        if (move.value == SCORE_UNDEFINED) {
            continue;
        }
        int move_loss = best_value - move.value;
        if (move_loss > max_loss_per_move || state.loss_sum + move_loss > target_loss_sum) {
            continue;
        }
        Board next_board = state.board.copy();
        calc_flip(&flip, &next_board, move.policy);
        next_board.move_board(&flip);
        result.next_states.emplace_back(
            next_board,
            state.transcript + idx_to_coord(move.policy),
            state.loss_sum + move_loss
        );
    }
    return result;
}

int contest_record_parallel_width() {
    return std::max(1, thread_pool.size() + 1);
}

void contest_record_push_next_states(
    std::deque<Contest_record_state> *tasks,
    const std::vector<Contest_record_state> &next_states
) {
    for (auto it = next_states.rbegin(); it != next_states.rend(); ++it) {
        tasks->emplace_back(*it);
    }
}

void contest_record_process_expand_result_locked(
    Contest_record_queue *queue,
    const Contest_record_expand_result &result,
    const std::string &initial_board,
    std::ofstream &ofs,
    std::vector<Contest_record_helper_update> *helper_updates
) {
    for (const Contest_record_leaf &leaf: result.leaves) {
        if (queue->n_generated >= queue->n_records_limit) {
            contest_record_request_stop_locked(queue, helper_updates);
            break;
        }
        if (queue->seen_transcripts.find(leaf.transcript) != queue->seen_transcripts.end()) {
            continue;
        }
        queue->seen_transcripts.insert(leaf.transcript);
        contest_record_write_record(ofs, initial_board, leaf.transcript, leaf.board, leaf.loss_sum, leaf.leaf_value, queue->n_generated);
        ++queue->n_generated;
        ofs.flush();
        if (queue->n_generated >= queue->n_records_limit) {
            contest_record_request_stop_locked(queue, helper_updates);
            break;
        }
    }
    if (!queue->stop && queue->n_generated < queue->n_records_limit) {
        contest_record_push_next_states(&queue->tasks, result.next_states);
    } else {
        contest_record_request_stop_locked(queue, helper_updates);
    }
}

void contest_record_worker_loop(
    Contest_record_queue *queue,
    const std::string &initial_board,
    Options *options,
    int max_loss_per_move,
    int target_loss_sum,
    int cut_empty,
    Contest_record_score_cache *score_cache,
    std::mutex *score_cache_mtx,
    std::ofstream *ofs,
    int n_workers,
    thread_id_t search_thread_id,
    const Contest_book *contest_book
) {
    while (true) {
        Contest_record_state state(Board(), "", 0);
        {
            std::unique_lock<std::mutex> lock(queue->mtx);
            queue->cv.wait(lock, [&]() {
                return queue->stop || !queue->tasks.empty();
            });
            if (queue->stop) {
                return;
            }
            state = queue->tasks.back();
            queue->tasks.pop_back();
            ++queue->active_workers;
        }

        Contest_record_expand_result result = contest_record_expand_state(
            state,
            options,
            max_loss_per_move,
            target_loss_sum,
            cut_empty,
            score_cache,
            score_cache_mtx,
            false,
            search_thread_id,
            queue,
            n_workers,
            contest_book
        );

        std::vector<Contest_record_helper_update> helper_updates;
        {
            std::lock_guard<std::mutex> lock(queue->mtx);
            --queue->active_workers;
            if (!queue->stop) {
                contest_record_process_expand_result_locked(queue, result, initial_board, *ofs, &helper_updates);
            }
            if (!queue->stop && queue->tasks.empty() && queue->active_workers == 0) {
                contest_record_request_stop_locked(queue, &helper_updates);
            }
            contest_record_rebalance_search_helpers_locked(queue, n_workers, &helper_updates);
        }
        contest_record_apply_helper_updates(helper_updates);
        queue->cv.notify_all();
    }
}

void contest_record_enumerate_exact_loss(
    Board board,
    const std::string &initial_board,
    Options *options,
    int max_loss_per_move,
    int target_loss_sum,
    int cut_empty,
    int n_records_limit,
    int *n_generated,
    std::ofstream &ofs,
    Contest_record_score_cache *score_cache,
    std::unordered_set<std::string> *seen_transcripts,
    const Contest_book *contest_book
) {
    std::mutex score_cache_mtx;
    Contest_record_queue queue(*n_generated, n_records_limit, *seen_transcripts);
    {
        std::lock_guard<std::mutex> lock(queue.mtx);
        queue.tasks.emplace_back(board, "", 0);
    }
    int n_workers = contest_record_parallel_width();
    std::cerr << "contest record worker queue threads " << n_workers << std::endl;
    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (int i = 0; i < n_workers; ++i) {
        workers.emplace_back(
            contest_record_worker_loop,
            &queue,
            std::cref(initial_board),
            options,
            max_loss_per_move,
            target_loss_sum,
            cut_empty,
            score_cache,
            &score_cache_mtx,
            &ofs,
            n_workers,
            contest_record_thread_id(i),
            contest_book
        );
    }
    queue.cv.notify_all();
    for (std::thread &worker: workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    *n_generated = queue.n_generated;
    *seen_transcripts = std::move(queue.seen_transcripts);
}

std::string contest_record_play_one_game(
    Board board_start,
    const std::string &initial_board,
    Options *options,
    int max_loss_per_move,
    int max_loss_total,
    int cut_empty,
    int game_idx
) {
    Board board = board_start.copy();
    std::string transcript;
    int loss_sum = 0;
    Flip flip;
    while (HW2 - board.n_discs() > cut_empty && board.check_pass()) {
        std::vector<Contest_record_scored_move> scored_moves = contest_record_score_moves(board, options->level, true, THREAD_ID_NONE, nullptr, 1, nullptr);
        if (scored_moves.empty() || scored_moves[0].value == SCORE_UNDEFINED) {
            break;
        }
        int best_value = scored_moves[0].value;
        std::vector<Contest_record_scored_move> candidates;
        for (const Contest_record_scored_move &move: scored_moves) {
            if (move.value == SCORE_UNDEFINED) {
                continue;
            }
            int loss = best_value - move.value;
            if (loss <= max_loss_per_move && loss_sum + loss <= max_loss_total) {
                candidates.emplace_back(move);
            }
        }
        if (candidates.empty()) {
            candidates.emplace_back(scored_moves[0]);
        }
        int selected_idx = myrandrange(0, (int)candidates.size());
        Contest_record_scored_move selected = candidates[selected_idx];
        loss_sum += best_value - selected.value;
        transcript += idx_to_coord(selected.policy);
        calc_flip(&flip, &board, selected.policy);
        board.move_board(&flip);
    }
    int leaf_value = contest_record_leaf_value(board, true, THREAD_ID_NONE, nullptr, 1);
    std::ostringstream oss;
    oss << "record: " << game_idx << '\n';
    oss << "initial board: " << initial_board << '\n';
    oss << "transcript: " << transcript << '\n';
    oss << "leaf board: " << board.to_str() << '\n';
    oss << "leaf empty: " << (HW2 - board.n_discs()) << '\n';
    oss << "leaf search depth: " << CONTEST_RECORD_LEAF_SEARCH_DEPTH << '\n';
    oss << "leaf search selectivity: " << SELECTIVITY_PERCENTAGE[CONTEST_RECORD_LEAF_SEARCH_MPC_LEVEL] << '\n';
    oss << "leaf value: " << leaf_value << '\n';
    oss << "loss sum: " << loss_sum << '\n';
    oss << '\n';
    return oss.str();
}

struct Contest_record_adversarial_line {
    Board board;
    std::string transcript;
    int opponent_loss_sum;

    Contest_record_adversarial_line(Board board_, std::string transcript_, int opponent_loss_sum_)
        : board(board_), transcript(std::move(transcript_)), opponent_loss_sum(opponent_loss_sum_) {}
};

constexpr const char *CONTEST_RECORD_ADVERSARIAL_GENERATION_MODE = "adversarial_v3";

std::vector<Contest_record_scored_move> contest_record_adversarial_book_candidates(
    const Board &board,
    const Contest_book *contest_book,
    int reply_margin,
    int engine_width
) {
    std::vector<Contest_record_scored_move> candidates;
    if (contest_book == nullptr) {
        return candidates;
    }
    Contest_book_entry entry;
    if (!contest_book->get(board, &entry)) {
        return candidates;
    }
    const uint64_t legal = board.get_legal();
    for (const Contest_book_move &move: entry.moves) {
        if (
            is_valid_policy(move.policy) &&
            (legal & (1ULL << move.policy)) &&
            move.value != SCORE_UNDEFINED
        ) {
            candidates.emplace_back(move.policy, move.value);
        }
    }
    Search_result selected_book_result;
    const int selected_book_policy = contest_book->get_search_result(board, &selected_book_result)
        ? selected_book_result.policy
        : MOVE_UNDEFINED;
    std::sort(candidates.begin(), candidates.end(), [&](const Contest_record_scored_move &a, const Contest_record_scored_move &b) {
        if (a.value != b.value) {
            return a.value > b.value;
        }
        // Match Contest_book::get_search_result exactly when several moves
        // share the best value.  The first adversarial probe must follow the
        // move that GGS would actually play, not a coordinate-order tie-break.
        if ((a.policy == selected_book_policy) != (b.policy == selected_book_policy)) {
            return a.policy == selected_book_policy;
        }
        return a.policy < b.policy;
    });
    if (!candidates.empty()) {
        const int best_value = candidates[0].value;
        candidates.erase(
            std::remove_if(
                candidates.begin(),
                candidates.end(),
                [&](const Contest_record_scored_move &move) {
                    return best_value - move.value > reply_margin;
                }
            ),
            candidates.end()
        );
    }
    if ((int)candidates.size() > engine_width) {
        candidates.erase(candidates.begin() + engine_width, candidates.end());
    }
    return candidates;
}

Contest_record_adversarial_line contest_record_play_adversarial_line(
    Board board,
    Options *options,
    int reply_margin,
    int reply_width,
    int engine_width,
    int cut_empty,
    int engine_parity,
    uint64_t variation_index,
    Contest_record_score_cache *score_cache,
    std::mutex *score_cache_mtx,
    const Contest_book *contest_book
) {
    std::string transcript;
    int opponent_loss_sum = 0;
    bool engine_to_move = engine_parity == 0;
    Flip flip;
    while (HW2 - board.n_discs() > cut_empty && !board.is_end()) {
        if (board.get_legal() == 0ULL) {
            board.pass();
            engine_to_move = !engine_to_move;
            continue;
        }

        int policy = MOVE_UNDEFINED;
        if (engine_to_move) {
            std::vector<Contest_record_scored_move> book_candidates = contest_record_adversarial_book_candidates(
                board,
                contest_book,
                reply_margin,
                engine_width
            );
            if (!book_candidates.empty()) {
                // Revalidate not only the current winner but also close book
                // alternatives.  A newly added record can change their
                // ordering, so following only the old winner leaves the new
                // winner untested after the next rebuild.
                const uint64_t selected_idx = variation_index % book_candidates.size();
                variation_index /= book_candidates.size();
                policy = book_candidates[selected_idx].policy;
            }
        }

        if (!is_valid_policy(policy)) {
            std::vector<Contest_record_scored_move> scored_moves = contest_record_score_moves_cached(
                board,
                options->level,
                true,
                THREAD_ID_NONE,
                score_cache,
                score_cache_mtx,
                nullptr,
                1,
                nullptr
            );
            if (scored_moves.empty() || scored_moves[0].value == SCORE_UNDEFINED) {
                break;
            }
            if (engine_to_move) {
                policy = scored_moves[0].policy;
            } else {
                const int best_value = scored_moves[0].value;
                std::vector<Contest_record_scored_move> candidates;
                for (const Contest_record_scored_move &move: scored_moves) {
                    if (move.value == SCORE_UNDEFINED || best_value - move.value > reply_margin) {
                        continue;
                    }
                    candidates.emplace_back(move);
                }
                if (candidates.empty()) {
                    candidates.emplace_back(scored_moves[0]);
                }
                // Strength is the primary ordering.  The previous generator
                // put every book escape before a stronger in-book reply and
                // therefore left the main line too early.  Only use book
                // coverage as a tie-break between equally scored replies.
                if (contest_book != nullptr) {
                    std::unordered_map<int, bool> exits_contest_book;
                    for (const Contest_record_scored_move &move: candidates) {
                        Board next_board = board.copy();
                        calc_flip(&flip, &next_board, move.policy);
                        next_board.move_board(&flip);
                        Search_result next_book_result;
                        exits_contest_book[move.policy] =
                            next_board.get_legal() != 0ULL &&
                            !contest_book->get_search_result(next_board, &next_book_result);
                    }
                    std::stable_sort(
                        candidates.begin(),
                        candidates.end(),
                        [&](const Contest_record_scored_move &a, const Contest_record_scored_move &b) {
                            if (a.value != b.value) {
                                return a.value > b.value;
                            }
                            if (exits_contest_book[a.policy] != exits_contest_book[b.policy]) {
                                return exits_contest_book[a.policy];
                            }
                            return a.policy < b.policy;
                        }
                    );
                }
                if ((int)candidates.size() > reply_width) {
                    candidates.erase(candidates.begin() + reply_width, candidates.end());
                }
                const uint64_t selected_idx = variation_index % candidates.size();
                variation_index /= candidates.size();
                policy = candidates[selected_idx].policy;
                opponent_loss_sum += best_value - candidates[selected_idx].value;
            }
        }

        if (!is_valid_policy(policy) || !(board.get_legal() & (1ULL << policy))) {
            break;
        }
        transcript += idx_to_coord(policy);
        calc_flip(&flip, &board, policy);
        board.move_board(&flip);
        engine_to_move = !engine_to_move;
    }
    return Contest_record_adversarial_line(board, transcript, opponent_loss_sum);
}

struct Contest_record_adversarial_beam_state {
    Board board;
    std::string transcript;
    int opponent_loss_sum;
    bool engine_to_move;
    int heuristic;

    Contest_record_adversarial_beam_state(
        Board board_,
        std::string transcript_,
        int opponent_loss_sum_,
        bool engine_to_move_,
        int heuristic_
    ) :
        board(board_),
        transcript(std::move(transcript_)),
        opponent_loss_sum(opponent_loss_sum_),
        engine_to_move(engine_to_move_),
        heuristic(heuristic_) {}
};

std::vector<Contest_record_scored_move> contest_record_adversarial_opponent_candidates(
    const Board &board,
    Options *options,
    int reply_margin,
    int reply_width,
    Contest_record_score_cache *score_cache,
    std::mutex *score_cache_mtx,
    const Contest_book *contest_book
) {
    std::vector<Contest_record_scored_move> scored_moves = contest_record_score_moves_cached(
        board,
        options->level,
        true,
        THREAD_ID_NONE,
        score_cache,
        score_cache_mtx,
        nullptr,
        1,
        nullptr
    );
    if (scored_moves.empty() || scored_moves[0].value == SCORE_UNDEFINED) {
        return {};
    }
    const int best_value = scored_moves[0].value;
    std::vector<Contest_record_scored_move> candidates;
    for (const Contest_record_scored_move &move: scored_moves) {
        if (move.value == SCORE_UNDEFINED || best_value - move.value > reply_margin) {
            continue;
        }
        candidates.emplace_back(move);
    }
    if (candidates.empty()) {
        candidates.emplace_back(scored_moves[0]);
    }
    if (contest_book != nullptr) {
        Flip flip;
        std::unordered_map<int, bool> exits_contest_book;
        for (const Contest_record_scored_move &move: candidates) {
            Board next_board = board.copy();
            calc_flip(&flip, &next_board, move.policy);
            next_board.move_board(&flip);
            Search_result next_book_result;
            exits_contest_book[move.policy] =
                next_board.get_legal() != 0ULL &&
                !contest_book->get_search_result(next_board, &next_book_result);
        }
        std::stable_sort(
            candidates.begin(),
            candidates.end(),
            [&](const Contest_record_scored_move &a, const Contest_record_scored_move &b) {
                if (a.value != b.value) {
                    return a.value > b.value;
                }
                if (exits_contest_book[a.policy] != exits_contest_book[b.policy]) {
                    return exits_contest_book[a.policy];
                }
                return a.policy < b.policy;
            }
        );
    }
    if ((int)candidates.size() > reply_width) {
        candidates.erase(candidates.begin() + reply_width, candidates.end());
    }
    return candidates;
}

std::vector<Contest_record_adversarial_line> contest_record_play_adversarial_beam(
    Board board,
    Options *options,
    int reply_margin,
    int reply_width,
    int engine_width,
    int cut_empty,
    int engine_parity,
    int beam_width,
    Contest_record_score_cache *score_cache,
    std::mutex *score_cache_mtx,
    const Contest_book *contest_book
) {
    std::vector<Contest_record_adversarial_beam_state> beam;
    beam.emplace_back(board, "", 0, engine_parity == 0, 0);
    Flip flip;
    while (true) {
        bool expanded_any = false;
        std::vector<Contest_record_adversarial_beam_state> expanded;
        for (Contest_record_adversarial_beam_state state: beam) {
            while (
                HW2 - state.board.n_discs() > cut_empty &&
                !state.board.is_end() &&
                state.board.get_legal() == 0ULL
            ) {
                state.board.pass();
                state.engine_to_move = !state.engine_to_move;
            }
            if (HW2 - state.board.n_discs() <= cut_empty || state.board.is_end()) {
                expanded.emplace_back(std::move(state));
                continue;
            }

            std::vector<Contest_record_scored_move> candidates;
            if (state.engine_to_move) {
                candidates = contest_record_adversarial_book_candidates(
                    state.board,
                    contest_book,
                    reply_margin,
                    engine_width
                );
                if (candidates.empty()) {
                    std::vector<Contest_record_scored_move> scored_moves = contest_record_score_moves_cached(
                        state.board,
                        options->level,
                        true,
                        THREAD_ID_NONE,
                        score_cache,
                        score_cache_mtx,
                        nullptr,
                        1,
                        nullptr
                    );
                    if (!scored_moves.empty() && scored_moves[0].value != SCORE_UNDEFINED) {
                        candidates.emplace_back(scored_moves[0]);
                    }
                }
            } else {
                candidates = contest_record_adversarial_opponent_candidates(
                    state.board,
                    options,
                    reply_margin,
                    reply_width,
                    score_cache,
                    score_cache_mtx,
                    contest_book
                );
            }
            if (candidates.empty()) {
                expanded.emplace_back(std::move(state));
                continue;
            }

            expanded_any = true;
            const int best_value = candidates[0].value;
            for (const Contest_record_scored_move &candidate: candidates) {
                Contest_record_adversarial_beam_state child = state;
                child.transcript += idx_to_coord(candidate.policy);
                if (!state.engine_to_move) {
                    child.opponent_loss_sum += best_value - candidate.value;
                }
                child.heuristic = state.engine_to_move ? candidate.value : -candidate.value;
                calc_flip(&flip, &child.board, candidate.policy);
                child.board.move_board(&flip);
                child.engine_to_move = !state.engine_to_move;
                expanded.emplace_back(std::move(child));
            }
        }
        if (!expanded_any) {
            beam = std::move(expanded);
            break;
        }

        std::sort(
            expanded.begin(),
            expanded.end(),
            [](const Contest_record_adversarial_beam_state &a, const Contest_record_adversarial_beam_state &b) {
                if (a.heuristic != b.heuristic) {
                    return a.heuristic < b.heuristic;
                }
                if (a.opponent_loss_sum != b.opponent_loss_sum) {
                    return a.opponent_loss_sum < b.opponent_loss_sum;
                }
                return a.transcript < b.transcript;
            }
        );
        std::unordered_set<std::string> unique_transcripts;
        beam.clear();
        for (Contest_record_adversarial_beam_state &state: expanded) {
            if (!unique_transcripts.insert(state.transcript).second) {
                continue;
            }
            beam.emplace_back(std::move(state));
            if ((int)beam.size() >= beam_width) {
                break;
            }
        }
        if (beam.empty()) {
            break;
        }
    }

    std::vector<Contest_record_adversarial_line> result;
    result.reserve(beam.size());
    for (Contest_record_adversarial_beam_state &state: beam) {
        result.emplace_back(state.board, std::move(state.transcript), state.opponent_loss_sum);
    }
    return result;
}

void contest_record_write_adversarial_record(
    std::ofstream &ofs,
    const std::string &initial_board,
    const Contest_record_adversarial_line &line,
    int leaf_value,
    int record_idx,
    int engine_parity,
    int reply_margin,
    int reply_width,
    int engine_width,
    uint64_t probe_index
) {
    ofs << "record: " << record_idx << '\n';
    ofs << "generation mode: " << CONTEST_RECORD_ADVERSARIAL_GENERATION_MODE << '\n';
    ofs << "engine parity: " << engine_parity << '\n';
    ofs << "reply margin: " << reply_margin << '\n';
    ofs << "reply width: " << reply_width << '\n';
    ofs << "engine width: " << engine_width << '\n';
    ofs << "probe: " << probe_index << '\n';
    ofs << "initial board: " << initial_board << '\n';
    ofs << "transcript: " << line.transcript << '\n';
    ofs << "leaf board: " << line.board.to_str() << '\n';
    ofs << "leaf empty: " << (HW2 - line.board.n_discs()) << '\n';
    ofs << "leaf search depth: " << CONTEST_RECORD_LEAF_SEARCH_DEPTH << '\n';
    ofs << "leaf search selectivity: " << SELECTIVITY_PERCENTAGE[CONTEST_RECORD_LEAF_SEARCH_MPC_LEVEL] << '\n';
    ofs << "leaf value: " << leaf_value << '\n';
    ofs << "loss sum: " << line.opponent_loss_sum << '\n';
    ofs << '\n';
}

void contest_record_adversarial_commandline(std::vector<std::string> arg, Options *options) {
    if (arg.size() < 8) {
        std::cerr << "[ERROR] [FATAL] please input <board> <n> <dir> <reply_margin> <reply_width> <engine_width> <cut_empty> <engine_parity>" << std::endl;
        std::exit(1);
    }
    int n_games = 0;
    int reply_margin = 0;
    int reply_width = 0;
    int engine_width = 0;
    int cut_empty = 0;
    int engine_parity = 0;
    try {
        n_games = std::stoi(arg[1]);
        reply_margin = std::stoi(arg[3]);
        reply_width = std::stoi(arg[4]);
        engine_width = std::stoi(arg[5]);
        cut_empty = std::stoi(arg[6]);
        engine_parity = std::stoi(arg[7]);
    } catch (const std::exception&) {
        std::cerr << "[ERROR] invalid adversarial contest record argument" << std::endl;
        std::exit(1);
    }
    if (n_games <= 0 || reply_margin < 0 || reply_width <= 0 || engine_width <= 0 || cut_empty < 0 || HW2 <= cut_empty || engine_parity < 0 || 1 < engine_parity) {
        std::cerr << "[ERROR] adversarial contest record argument out of range" << std::endl;
        std::exit(1);
    }

    Board board_start;
    std::string initial_board;
    if (!contest_record_canonical_start(arg[0], &board_start, &initial_board)) {
        std::exit(1);
    }
    if (!options->contest_book) {
        std::cerr << "[ERROR] adversarial contest record generation requires -contestbook" << std::endl;
        std::exit(1);
    }
    Contest_book contest_book;
    std::filesystem::path contest_book_path = contest_book_path_for_start(options->contest_book_dir, initial_board);
    if (!contest_book.init(contest_book_path.string(), true)) {
        std::cerr << "[ERROR] adversarial contest book is unavailable for " << initial_board << std::endl;
        std::exit(1);
    }

    std::filesystem::path out_dir(arg[2]);
    std::filesystem::create_directories(out_dir);
    std::unordered_set<std::string> seen_transcripts = contest_record_load_existing_transcripts(out_dir, initial_board);
    std::filesystem::path out_file = out_dir / (get_current_datetime_for_file() + "_adversarial_" + std::to_string(engine_parity) + "_" + std::to_string(tim()) + ".txt");
    std::ofstream ofs(out_file);
    if (!ofs) {
        std::cerr << "[ERROR] can't open adversarial contest record file " << out_file.string() << std::endl;
        std::exit(1);
    }

    uint64_t strt = tim();
    int n_generated = 0;
    Contest_record_score_cache score_cache;
    std::mutex score_cache_mtx;
    std::vector<Contest_record_adversarial_line> probes;
    probes.emplace_back(contest_record_play_adversarial_line(
        board_start,
        options,
        reply_margin,
        reply_width,
        engine_width,
        cut_empty,
        engine_parity,
        0,
        &score_cache,
        &score_cache_mtx,
        &contest_book
    ));
    const int beam_width = std::max({n_games, reply_width, engine_width});
    std::vector<Contest_record_adversarial_line> beam = contest_record_play_adversarial_beam(
        board_start,
        options,
        reply_margin,
        reply_width,
        engine_width,
        cut_empty,
        engine_parity,
        beam_width,
        &score_cache,
        &score_cache_mtx,
        &contest_book
    );
    std::unordered_set<std::string> probe_transcripts;
    probe_transcripts.insert(probes[0].transcript);
    for (Contest_record_adversarial_line &line: beam) {
        if ((int)probes.size() >= n_games) {
            break;
        }
        if (probe_transcripts.insert(line.transcript).second) {
            probes.emplace_back(std::move(line));
        }
    }

    for (uint64_t probe_index = 0; probe_index < probes.size(); ++probe_index) {
        Contest_record_adversarial_line &line = probes[probe_index];
        if (line.transcript.empty() || seen_transcripts.find(line.transcript) != seen_transcripts.end()) {
            continue;
        }
        int leaf_value = contest_record_leaf_value(line.board, true, THREAD_ID_NONE, nullptr, 1);
        if (leaf_value == SCORE_UNDEFINED) {
            continue;
        }
        contest_record_write_adversarial_record(
            ofs,
            initial_board,
            line,
            leaf_value,
            n_generated,
            engine_parity,
            reply_margin,
            reply_width,
            engine_width,
            probe_index
        );
        seen_transcripts.insert(line.transcript);
        ++n_generated;
        ofs.flush();
    }
    ofs.close();
    if (n_generated == 0) {
        std::error_code remove_error;
        std::filesystem::remove(out_file, remove_error);
    }
    std::cerr << "adversarial contest record generation probed " << probes.size()
              << " generated " << n_generated
              << " engine_parity " << engine_parity << " in " << tim() - strt << " ms" << std::endl;
}

void contest_record_commandline(std::vector<std::string> arg, Options *options) {
    if (arg.size() < 6) {
        std::cerr << "[ERROR] [FATAL] please input <board> <n> <dir> <per_move_loss> <total_loss> <cut_empty>" << std::endl;
        std::exit(1);
    }
    int n_games = 0;
    int max_loss_per_move = 0;
    int max_loss_total = 0;
    int cut_empty = 0;
    try {
        n_games = std::stoi(arg[1]);
        max_loss_per_move = std::stoi(arg[3]);
        max_loss_total = std::stoi(arg[4]);
        cut_empty = std::stoi(arg[5]);
    } catch (const std::exception&) {
        std::cerr << "[ERROR] invalid contest record argument" << std::endl;
        std::exit(1);
    }
    if (n_games <= 0 || max_loss_per_move < 0 || max_loss_total < 0 || cut_empty < 0 || HW2 <= cut_empty) {
        std::cerr << "[ERROR] contest record argument out of range" << std::endl;
        std::exit(1);
    }
    Board board_start;
    std::string initial_board;
    if (!contest_record_canonical_start(arg[0], &board_start, &initial_board)) {
        std::exit(1);
    }

    std::filesystem::path out_dir(arg[2]);
    std::filesystem::create_directories(out_dir);
    std::unordered_set<std::string> seen_transcripts = contest_record_load_existing_transcripts(out_dir, initial_board);
    Contest_book contest_book;
    Contest_book *contest_book_ptr = nullptr;
    if (options->contest_book) {
        std::filesystem::path contest_book_path = contest_book_path_for_start(options->contest_book_dir, initial_board);
        if (contest_book.init(contest_book_path.string(), true)) {
            contest_book_ptr = &contest_book;
        }
    }
    std::filesystem::path out_file = out_dir / (get_current_datetime_for_file() + "_" + std::to_string(tim()) + ".txt");
    std::ofstream ofs(out_file);
    if (!ofs) {
        std::cerr << "[ERROR] can't open contest record file " << out_file.string() << std::endl;
        std::exit(1);
    }
    uint64_t strt = tim();
    std::cerr << "contest record generation start games " << n_games
              << " level " << options->level
              << " per_move_loss " << max_loss_per_move
              << " total_loss " << max_loss_total
              << " cut_empty " << cut_empty
              << " existing " << seen_transcripts.size()
              << " output " << out_file.string() << std::endl;
    int n_generated = 0;
    Contest_record_score_cache score_cache;
    for (int target_loss_sum = 0; target_loss_sum <= max_loss_total && n_generated < n_games; ++target_loss_sum) {
        int n_before = n_generated;
        std::cerr << "contest record enumerate loss " << target_loss_sum << std::endl;
        contest_record_enumerate_exact_loss(
            board_start,
            initial_board,
            options,
            max_loss_per_move,
            target_loss_sum,
            cut_empty,
            n_games,
            &n_generated,
            ofs,
            &score_cache,
            &seen_transcripts,
            contest_book_ptr
        );
        std::cerr << "contest record loss " << target_loss_sum
                  << " generated " << (n_generated - n_before)
                  << " total " << n_generated << "/" << n_games << std::endl;
    }
    std::cerr << "contest record generation done " << n_generated << "/" << n_games << " in " << tim() - strt << " ms" << std::endl;
}
#endif

void self_play(std::vector<std::string> arg, Options *options, State *state) {
    int n_games, n_random_moves;
    if (arg.size() < 2) {
        std::cerr << "[ERROR] [FATAL] please input arguments" << std::endl;
        std::exit(1);
    }
    std::string str_n_games = arg[0];
    std::string str_n_random_moves = arg[1];
    try{
        n_games = std::stoi(str_n_games);
        n_random_moves = std::stoi(str_n_random_moves);
    } catch (const std::invalid_argument& e) {
        std::cout << str_n_games << " " << str_n_random_moves << " invalid argument" << std::endl;
        std::exit(1);
    } catch (const std::out_of_range& e) {
        std::cout << str_n_games << " " << str_n_random_moves << " out of range" << std::endl;
        std::exit(1);
    }
    std::cerr << n_games << " games with " << n_random_moves << " random moves" << std::endl;
    uint64_t strt = tim();
    Board board_start;
    board_start.reset();
    if (thread_pool.size() == 0) {
        for (int i = 0; i < n_games; ++i) {
            Self_play_result result = self_play_task(board_start, "", {}, options, false, n_random_moves, SELF_PLAY_N_TRY);
            print_self_play_game(result.transcript, board_start, BLACK, result.moves, options);
        }
    } else {
        int n_games_done = 0;
        std::vector<std::future<Self_play_result>> tasks;
        while (n_games_done < n_games) {
            if (thread_pool.get_n_idle() && (int)tasks.size() < n_games) {
                bool pushed = false;
                tasks.emplace_back(thread_pool.push(&pushed, std::bind(&self_play_task, board_start, "", std::vector<Self_play_move>(), options, false, n_random_moves, SELF_PLAY_N_TRY)));
                if (!pushed) {
                    tasks.pop_back();
                }
            }
            for (std::future<Self_play_result> &task: tasks) {
                if (task.valid()) {
                    if (task.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                        Self_play_result result = task.get();
                        print_self_play_game(result.transcript, board_start, BLACK, result.moves, options);
                        ++n_games_done;
                    }
                }
            }
            if (0 < n_games - n_games_done && n_games - n_games_done < thread_pool.size()) {
                std::vector<Self_play_result> results_mid;
                global_searching = false;
                    for (std::future<Self_play_result> &task: tasks) {
                        if (task.valid()) {
                            results_mid.emplace_back(task.get());
                        }
                    }
                global_searching = true;
                for (Self_play_result &result_mid: results_mid) {
                    const std::string &transcript_mid = result_mid.transcript;
                    Board board_start_mid = board_start.copy();
                    Flip flip;
                    for (int i = 0; i < transcript_mid.size(); i += 2) {
                        int x = transcript_mid[i] - 'a';
                        int y = transcript_mid[i + 1] - '1';
                        int coord = HW2_M1 - (y * HW + x);
                        calc_flip(&flip, &board_start_mid, coord);
                        board_start_mid.move_board(&flip);
                        if (board_start_mid.get_legal() == 0) {
                            board_start_mid.pass();
                        }
                    }
                    int n_random_moves_additional = std::max(0, n_random_moves - (int)transcript_mid.size() / 2);
                    Self_play_result result = self_play_task(board_start_mid, transcript_mid, result_mid.moves, options, true, n_random_moves_additional, SELF_PLAY_N_TRY);
                    print_self_play_game(result.transcript, board_start, BLACK, result.moves, options);
                    ++n_games_done;
                }
            }
        }
    }
    global_searching = false;
    std::cerr << "done in " << tim() - strt << " ms" << std::endl;
}

void self_play_line(std::vector<std::string> arg, Options *options, State *state) {
    if (arg.size() < 1) {
        std::cerr << "please input opening file" << std::endl;
        std::exit(1);
    }
    std::string opening_file = arg[0];
    std::cerr << "selfplay with opening file " << opening_file << std::endl;
    std::ifstream ifs(opening_file);
    if (!ifs) {
        std::cerr << "[ERROR] can't open file " << opening_file << std::endl;
        std::exit(1);
    }
    uint64_t strt = tim();
    std::string line;
    Board board_start;
    Search_result result;
    std::vector<std::pair<std::string, Board>> board_list;
    std::vector<std::vector<Self_play_move>> opening_moves_list;
    while (std::getline(ifs, line)) {
        board_start.reset();
        std::vector<Self_play_move> opening_moves;
        if (!play_transcript_line(&board_start, &line)) {
            std::cerr << "[ERROR] invalid transcript " << line << std::endl;
            std::exit(1);
        }
        std::transform(line.begin(), line.end(), line.begin(), ::tolower); // moves are appended in lower case
        for (size_t i = 0; i < line.size(); i += 2) {
            opening_moves.emplace_back(Self_play_move{get_coord_from_chars(line[i], line[i + 1]), false, 0, 0});
        }
        board_list.emplace_back(std::make_pair(line, board_start));
        opening_moves_list.emplace_back(opening_moves);
    }
    Board board_initial;
    board_initial.reset();
    if (thread_pool.size() == 0) {
        for (int i = 0; i < (int)board_list.size(); ++i) {
            Self_play_result result = self_play_task(board_list[i].second, board_list[i].first, opening_moves_list[i], options, false, 0, SELF_PLAY_N_TRY);
            print_self_play_game(result.transcript, board_initial, BLACK, result.moves, options);
        }
    } else {
        int task_idx = 0;
        int print_idx = 0;
        int n_running_task = 0;
        std::vector<std::future<Self_play_result>> tasks;
        std::vector<Self_play_result> results;
        int n_games = board_list.size();
        while (print_idx < n_games) {
            // add task
            if (thread_pool.get_n_idle() && tasks.size() < n_games) {
                bool pushed = false;
                tasks.emplace_back(thread_pool.push(&pushed, std::bind(&self_play_task, board_list[task_idx].second, board_list[task_idx].first, opening_moves_list[task_idx], options, false, 0, SELF_PLAY_N_TRY)));
                if (pushed) {
                    ++task_idx;
                    ++n_running_task;
                    results.emplace_back(Self_play_result());
                } else {
                    tasks.pop_back();
                }
            }
            // check if task ends
            for (int i = 0; i < tasks.size(); ++i) {
                if (tasks[i].valid()) {
                    if (tasks[i].wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                        --n_running_task;
                        results[i] = tasks[i].get();
                    }
                }
            }
            // print result
            if (tasks.size() > print_idx) {
                for (int i = print_idx; i < results.size(); ++i) {
                    if (results[i].transcript != "") {
                        print_self_play_game(results[i].transcript, board_initial, BLACK, results[i].moves, options);
                        ++print_idx;
                    } else {
                        break;
                    }
                }
            }
            // special case
            if (task_idx == n_games && 0 < n_running_task && n_running_task < thread_pool.size()) {
                std::vector<std::pair<int, Self_play_result>> mid_tasks;
                global_searching = false;
                    for (int i = 0; i < tasks.size(); ++i) {
                        if (tasks[i].valid()) {
                            Self_play_result result_mid = tasks[i].get();
                            //std::cerr << "mid task " << i << " " << result_mid.transcript << std::endl;
                            mid_tasks.emplace_back(std::make_pair(i, result_mid));
                        }
                    }
                global_searching = true;
                for (std::pair<int, Self_play_result> &mid_task: mid_tasks) {
                    const std::string &transcript_mid = mid_task.second.transcript;
                    Board board_start_mid;
                    board_start_mid.reset();
                    Flip flip;
                    for (int i = 0; i < transcript_mid.size(); i += 2) {
                        int x = transcript_mid[i] - 'a';
                        int y = transcript_mid[i + 1] - '1';
                        int coord = HW2_M1 - (y * HW + x);
                        calc_flip(&flip, &board_start_mid, coord);
                        board_start_mid.move_board(&flip);
                        if (board_start_mid.get_legal() == 0) {
                            board_start_mid.pass();
                        }
                    }
                    //std::cerr << "additional " << mid_task.first << " " << transcript_mid << " " << board_start_mid.to_str() << std::endl;
                    Self_play_result result = self_play_task(board_start_mid, transcript_mid, mid_task.second.moves, options, true, 0, SELF_PLAY_N_TRY);
                    //std::cerr << "additional got " << mid_task.first << " " << result.transcript << std::endl;
                    results[mid_task.first] = result;
                    --n_running_task;
                    for (int i = print_idx; i < results.size(); ++i) {
                        if (results[i].transcript != "") {
                            print_self_play_game(results[i].transcript, board_initial, BLACK, results[i].moves, options);
                            ++print_idx;
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }
    std::cerr << "done in " << tim() - strt << " ms" << std::endl;
}


void self_play_board(std::vector<std::string> arg, Options *options, State *state) {
    if (arg.size() < 1) {
        std::cerr << "please input opening board file" << std::endl;
        std::exit(1);
    }
    std::string opening_board_file = arg[0];
    std::cerr << "selfplay with opening board file " << opening_board_file << std::endl;
    std::ifstream ifs(opening_board_file);
    if (!ifs) {
        std::cerr << "[ERROR] can't open file " << opening_board_file << std::endl;
        std::exit(1);
    }
    uint64_t strt = tim();
    std::string line;
    Search_result result;
    std::vector<std::pair<std::string, Board>> board_list;
    std::vector<int> player_list;
    while (std::getline(ifs, line)) {
        std::pair<Board, int> board_player = convert_board_from_str(line);
        if (board_player.second != BLACK && board_player.second != WHITE) {
            std::cerr << "[ERROR] can't convert board " << line << std::endl;
            std::exit(1);
        }
        board_list.emplace_back(std::make_pair(line, board_player.first));
        player_list.emplace_back(board_player.second);
    }
    if (thread_pool.size() == 0) {
        for (int i = 0; i < (int)board_list.size(); ++i) {
            Self_play_result result = self_play_task(board_list[i].second, "", {}, options, false, 0, SELF_PLAY_N_TRY);
            print_self_play_game(board_list[i].first + " " + result.transcript, board_list[i].second, player_list[i], result.moves, options);
        }
    } else {
        int print_task_idx = 0;
        std::vector<std::future<Self_play_result>> tasks;
        for (std::pair<std::string, Board> start_position: board_list) {
            bool go_to_next_task = false;
            while (!go_to_next_task) {
                if (thread_pool.get_n_idle() && tasks.size() < board_list.size()) {
                    bool pushed = false;
                    tasks.emplace_back(thread_pool.push(&pushed, std::bind(&self_play_task, start_position.second, "", std::vector<Self_play_move>(), options, false, 0, SELF_PLAY_N_TRY)));
                    if (pushed) {
                        go_to_next_task = true;
                    } else {
                        tasks.pop_back();
                    }
                }
                if (tasks.size() > print_task_idx) {
                    if (tasks[print_task_idx].valid()) {
                        if (tasks[print_task_idx].wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                            Self_play_result result = tasks[print_task_idx].get();
                            print_self_play_game(board_list[print_task_idx].first + " " + result.transcript, board_list[print_task_idx].second, player_list[print_task_idx], result.moves, options);
                            ++print_task_idx;
                        }
                    } else {
                        std::cerr << "[ERROR] task not valid" << std::endl;
                        std::exit(1);
                    }
                }
            }
        }
        while (print_task_idx < tasks.size()) {
            if (tasks[print_task_idx].valid()) {
                Self_play_result result = tasks[print_task_idx].get();
                print_self_play_game(board_list[print_task_idx].first + " " + result.transcript, board_list[print_task_idx].second, player_list[print_task_idx], result.moves, options);
                ++print_task_idx;
            } else {
                std::cerr << "[ERROR] task not valid" << std::endl;
                std::exit(1);
            }
        }
    }
    std::cerr << "done in " << tim() - strt << " ms" << std::endl;
}

void self_play_lossless_lines_task(Board board, const std::string starting_board, Options *options, const int to_n_discs, std::vector<int> &transcript) {
    if (board.n_discs() >= to_n_discs) {
        std::cout << starting_board << " ";
        for (int &cell: transcript) {
            std::cout << idx_to_coord(cell);
        }
        //std::cout << " " << board.to_str() << std::endl;
        //Search_result accurate_search_result = ai(board, 28, true, 0, true, true);
        //int accurate_val = accurate_search_result.value;
        //std::cout << " " << accurate_val << std::endl;
        std::cout << std::endl;
        return;
    }
    if (board.is_end()) {
        std::cout << starting_board << " ";
        for (int &cell: transcript) {
            std::cout << idx_to_coord(cell);
        }
        //std::cout << " " << board.to_str() << " END" << std::endl;
        //std::cout << " " << board.score_player() << std::endl;
        std::cout << std::endl;
        return;
    }
    uint64_t legal = board.get_legal();
    if (legal == 0) {
        board.pass();
        legal = board.get_legal();
    }
    Flip flip;
    Search_result search_result = ai_with_settings(board, options, true, false);
    calc_flip(&flip, &board, search_result.policy);
    board.move_board(&flip);
    transcript.emplace_back(search_result.policy);
        self_play_lossless_lines_task(board, starting_board, options, to_n_discs, transcript);
    transcript.pop_back();
    board.undo_board(&flip);
    legal ^= 1ULL << search_result.policy;
    int best_score = search_result.value;
    //int best_move = search_result.policy;
    int alpha = best_score - 2; // accept best - 1
    int beta = best_score;
    while (legal) {
        search_result = ai_legal_window_with_settings(board, alpha, beta, options, true, false, legal);
        if (search_result.value <= alpha) {
            break;
        }
        //std::cerr << board.to_str() << " best " << idx_to_coord(best_move) << " " << best_score << " alt " << idx_to_coord(search_result.policy) << " " << search_result.value << " [" << alpha << "," << beta << "]" << std::endl;
        calc_flip(&flip, &board, search_result.policy);
        board.move_board(&flip);
        transcript.emplace_back(search_result.policy);
            self_play_lossless_lines_task(board, starting_board, options, to_n_discs, transcript);
        transcript.pop_back();
        board.undo_board(&flip);
        legal ^= 1ULL << search_result.policy;
    }
}

void self_play_board_lossless_lines(std::vector<std::string> arg, Options *options, State *state) {
    if (arg.size() < 2) {
        std::cerr << "please input opening board file and to_n_discs" << std::endl;
        std::exit(1);
    }
    std::string opening_board_file = arg[0];
    int to_n_discs = 0;
    try{
        to_n_discs = std::stoi(arg[1]);
    } catch (const std::invalid_argument& e) {
        std::cout << arg[1] << " invalid argument" << std::endl;
        std::exit(1);
    } catch (const std::out_of_range& e) {
        std::cout << arg[1] << " out of range" << std::endl;
        std::exit(1);
    }
    if (to_n_discs > HW2) {
        to_n_discs = HW2;
    }
    std::cerr << "selfplay with opening board file " << opening_board_file << " to " << to_n_discs << " discs" << std::endl;
    std::ifstream ifs(opening_board_file);
    if (!ifs) {
        std::cerr << "[ERROR] can't open file " << opening_board_file << std::endl;
        std::exit(1);
    }
    uint64_t strt = tim();
    std::string line;
    Search_result result;
    std::vector<std::pair<std::string, Board>> board_list;
    while (std::getline(ifs, line)) {
        std::pair<Board, int> board_player = convert_board_from_str(line);
        if (board_player.second != BLACK && board_player.second != WHITE) {
            std::cerr << "[ERROR] can't convert board " << line << std::endl;
            std::exit(1);
        }
        board_list.emplace_back(std::make_pair(line, board_player.first));
    }
    int idx = 0;
    for (std::pair<std::string, Board> start_position: board_list) {
        ++idx;
        double percent = (double)idx / board_list.size() * 100.0;
        std::cerr << idx << "/" << board_list.size() << " " << percent << "%" << std::endl;
        std::vector<int> transcript;
        self_play_lossless_lines_task(start_position.second, start_position.first, options, to_n_discs, transcript);
    }
    std::cerr << "done in " << tim() - strt << " ms" << std::endl;
}



Board get_random_board(int n_random_moves) {
    Board board;
    Flip flip;
    for (;;) {
        board.reset();
        for (int j = 0; j < n_random_moves && board.check_pass(); ++j) {
            uint64_t legal = board.get_legal();
            int random_idx = myrandrange(0, pop_count_ull(legal));
            int t = 0;
            for (uint_fast8_t cell = first_bit(&legal); legal; cell = next_bit(&legal)) {
                if (t == random_idx) {
                    calc_flip(&flip, &board, cell);
                    break;
                }
                ++t;
            }
            board.move_board(&flip);
        }
        if (board.check_pass()) {
            return board;
        }
    }
    return board; // error
}

bool get_random_board_by_score_range(int score_min, int score_max, int n_moves, int adjustment_level, Board *board, std::string *opening_transcript) {
    struct Cerr_redirect_guard {
        std::streambuf *backup;
        explicit Cerr_redirect_guard(std::streambuf *new_buffer) {
            backup = std::cerr.rdbuf(new_buffer);
        }
        ~Cerr_redirect_guard() {
            std::cerr.rdbuf(backup);
        }
    };
    constexpr int LIGHT_LEVEL = 1;
    constexpr int MID_LEVEL = 15;
    int n_tries = 0;
    for (;;) {
        ++n_tries;
        bool searching = true;
        std::vector<int> random_moves;
        {
            // Suppress random board generator progress logs for commandline usage.
            std::ostringstream random_board_generator_log_sink;
            Cerr_redirect_guard cerr_redirect_guard(random_board_generator_log_sink.rdbuf());
            random_moves = random_board_generator(score_min, score_max, n_moves, LIGHT_LEVEL, MID_LEVEL, adjustment_level, &searching);
        }
        bool success = (int)random_moves.size() == n_moves;
        if (success) {
            opening_transcript->clear();
            board->reset();
            Flip flip;
            for (int policy : random_moves) {
                *opening_transcript += idx_to_coord(policy);
                calc_flip(&flip, board, policy);
                if (flip.flip == 0ULL) {
                    if (board->get_legal() == 0ULL && !board->is_end()) {
                        board->pass();
                        calc_flip(&flip, board, policy);
                    }
                }
                if (flip.flip == 0ULL) {
                    success = false;
                    break;
                }
                board->move_board(&flip);
                if (board->get_legal() == 0ULL && !board->is_end()) {
                    board->pass();
                }
            }
        }
        if (success) {
            return true;
        }
        if (n_tries % 50 == 0) {
            std::cerr << "[WARNING] random board generation retry count reached " << n_tries
                      << " (score range [" << score_min << ", " << score_max << "], n_moves " << n_moves << ")" << std::endl;
        }
    }
}

void self_play_random_board(std::vector<std::string> arg, Options *options, State *state) {
    int n_games, score_min, score_max, n_moves;
    if (arg.size() < 4) {
        std::cerr << "[ERROR] [FATAL] please input arguments" << std::endl;
        std::exit(1);
    }
    std::string str_n_games = arg[0];
    std::string str_score_min = arg[1];
    std::string str_score_max = arg[2];
    std::string str_n_moves = arg[3];
    try {
        n_games = std::stoi(str_n_games);
        score_min = std::stoi(str_score_min);
        score_max = std::stoi(str_score_max);
        n_moves = std::stoi(str_n_moves);
    } catch (const std::invalid_argument& e) {
        std::cout << str_n_games << " " << str_score_min << " " << str_score_max << " " << str_n_moves << " invalid argument" << std::endl;
        std::exit(1);
    } catch (const std::out_of_range& e) {
        std::cout << str_n_games << " " << str_score_min << " " << str_score_max << " " << str_n_moves << " out of range" << std::endl;
        std::exit(1);
    }
    if (n_games <= 0) {
        std::cout << "n_games must be positive" << std::endl;
        std::exit(1);
    }
    if (score_min < -HW2 || score_max > HW2 || score_min > score_max) {
        std::cout << "score range must be in [-" << HW2 << ", " << HW2 << "] and score_min <= score_max" << std::endl;
        std::exit(1);
    }
    if (n_moves < 0 || n_moves > HW2 - 4) {
        std::cout << "n_moves must be in [0, " << HW2 - 4 << "]" << std::endl;
        std::exit(1);
    }
    std::cerr << n_games << " games with random generated board score range [" << score_min << ", " << score_max << "] at " << n_moves << " moves" << std::endl;
    uint64_t strt = tim();
    for (int i = 0; i < n_games; ++i) {
        Board board_start;
        std::string opening_transcript;
        get_random_board_by_score_range(score_min, score_max, n_moves, options->level, &board_start, &opening_transcript);
        std::vector<Self_play_move> opening_moves;
        for (size_t j = 0; j < opening_transcript.size(); j += 2) {
            opening_moves.emplace_back(Self_play_move{get_coord_from_chars(opening_transcript[j], opening_transcript[j + 1]), false, 0, 0});
        }
        Self_play_result result = self_play_task(board_start, opening_transcript, opening_moves, options, true, 0, SELF_PLAY_N_TRY);
        Board board_initial;
        board_initial.reset();
        print_self_play_game(result.transcript, board_initial, BLACK, result.moves, options);
    }
    global_searching = false;
    std::cerr << "done in " << tim() - strt << " ms" << std::endl;
}

void generate_random_board(std::vector<std::string> arg, Options *options, State *state) {
    int n_boards, score_min, score_max, n_moves;
    if (arg.size() < 4) {
        std::cerr << "[ERROR] [FATAL] please input arguments" << std::endl;
        std::exit(1);
    }
    std::string str_n_boards = arg[0];
    std::string str_score_min = arg[1];
    std::string str_score_max = arg[2];
    std::string str_n_moves = arg[3];
    try {
        n_boards = std::stoi(str_n_boards);
        score_min = std::stoi(str_score_min);
        score_max = std::stoi(str_score_max);
        n_moves = std::stoi(str_n_moves);
    } catch (const std::invalid_argument& e) {
        std::cout << str_n_boards << " " << str_score_min << " " << str_score_max << " " << str_n_moves << " invalid argument" << std::endl;
        std::exit(1);
    } catch (const std::out_of_range& e) {
        std::cout << str_n_boards << " " << str_score_min << " " << str_score_max << " " << str_n_moves << " out of range" << std::endl;
        std::exit(1);
    }
    if (n_boards <= 0) {
        std::cout << "n_boards must be positive" << std::endl;
        std::exit(1);
    }
    if (score_min < -HW2 || score_max > HW2 || score_min > score_max) {
        std::cout << "score range must be in [-" << HW2 << ", " << HW2 << "] and score_min <= score_max" << std::endl;
        std::exit(1);
    }
    if (n_moves < 0 || n_moves > HW2 - 4) {
        std::cout << "n_moves must be in [0, " << HW2 - 4 << "]" << std::endl;
        std::exit(1);
    }
    std::cerr << n_boards << " random boards with score range [" << score_min << ", " << score_max << "] at " << n_moves << " moves" << std::endl;
    uint64_t strt = tim();
    for (int i = 0; i < n_boards; ++i) {
        Board board;
        std::string opening_transcript;
        get_random_board_by_score_range(score_min, score_max, n_moves, options->level, &board, &opening_transcript);
        std::cout << opening_transcript << std::endl;
    }
    std::cerr << "done in " << tim() - strt << " ms" << std::endl;
}


void solve_random(std::vector<std::string> arg, Options *options, State *state) {
    int n_boards, n_random_moves;
    auto parse_count = [](const std::string& text, int& count) {
        const char* end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, count);
        return result.ec == std::errc{} && result.ptr == end;
    };
    // The generated board must still have a legal move after the random prefix.
    if (arg.size() != 2 || !parse_count(arg[0], n_boards) || n_boards <= 0 ||
            !parse_count(arg[1], n_random_moves) || n_random_moves < 0 || n_random_moves >= HW2 - 4) {
        std::cerr << "[ERROR] -sr requires a positive board count and 0 to " << HW2 - 5 << " random moves" << std::endl;
        std::exit(1);
    }
    std::cerr << n_boards << " boards with " << n_random_moves << " random moves" << std::endl;
    uint64_t strt = tim();
    if (thread_pool.size() == 0) {
        for (int i = 0; i < n_boards; ++i) {
            Board board = get_random_board(n_random_moves);
            Search_result result = ai_with_settings(board, options, false, options->show_log);
            std::cout << board.to_str().substr(0, 64) << " " << result.value << std::endl;
        }
    } else {
        int n_boards_done = 0;
        std::vector<std::pair<Board, std::future<Search_result>>> tasks;
        while (n_boards_done < n_boards) {
            if (thread_pool.get_n_idle() && (int)tasks.size() < n_boards) {
                bool pushed = false;
                Board board = get_random_board(n_random_moves);
                tasks.emplace_back(std::make_pair(board, thread_pool.push(&pushed, std::bind(&ai_with_settings, board, options, false, options->show_log))));
                if (!pushed) {
                    tasks.pop_back();
                }
            }
            for (std::pair<Board, std::future<Search_result>> &task: tasks) {
                if (task.second.valid()) {
                    if (task.second.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                        Search_result result = task.second.get();
                        std::cout << task.first.to_str().substr(0, 64) << " " << result.value << std::endl;
                        ++n_boards_done;
                    }
                }
            }
            if (0 < n_boards - n_boards_done && n_boards - n_boards_done < thread_pool.size()) {
                std::vector<Board> boards_mid;
                global_searching = false;
                    for (std::pair<Board, std::future<Search_result>> &task: tasks) {
                        if (task.second.valid()) {
                            (void)task.second.get();
                            boards_mid.emplace_back(task.first);
                        }
                    }
                global_searching = true;
                for (Board &board: boards_mid) {
                    Search_result result = ai_with_settings(board, options, true, options->show_log);
                    std::cout << board.to_str().substr(0, 64) << " " << result.value << std::endl;
                    ++n_boards_done;
                }
            }
        }
    }
    global_searching = false;
    std::cerr << "done in " << tim() - strt << " ms" << std::endl;
}


void perft_commandline(std::vector<std::string> arg) {
    if (arg.size() < 2) {
        std::cerr << "please input <depth> <mode>" << std::endl;
        std::exit(1);
    }
    int depth, mode;
    std::string str_depth = arg[0];
    std::string str_mode = arg[1];
    try{
        depth = std::stoi(str_depth);
        mode = std::stoi(str_mode);
    } catch (const std::invalid_argument& e) {
        std::cout << str_depth << " " << str_mode << " invalid argument" << std::endl;
        std::exit(1);
    } catch (const std::out_of_range& e) {
        std::cout << str_depth << " " << str_mode << " out of range" << std::endl;
        std::exit(1);
    }
    if (mode != 1 && mode != 2) {
        std::cout << "mode must be 1 or 2, got " << mode << std::endl;
        std::exit(1);
    }
    if (depth <= 0 || 60 < depth) {
        std::cout << "depth must be in [1, 60], got " << depth << std::endl;
        std::exit(1);
    }
    Board board;
    board.reset();
    uint64_t strt = tim();
    uint64_t res;
    if (mode == 1) {
        res = perft(&board, depth, false);
    } else {
        res = perft_no_pass_count(&board, depth, false);
    }
    std::cout << "perft mode " << mode << " depth " << depth << " " << res << " leaves found in " << tim() - strt << " ms" << std::endl;
}

void minimax_commandline(std::vector<std::string> arg) {
    if (arg.size() < 1) {
        std::cerr << "please input <depth>" << std::endl;
        std::exit(1);
    }
    int depth;
    std::string str_depth = arg[0];
    try{
        depth = std::stoi(str_depth);
    } catch (const std::invalid_argument& e) {
        std::cout << str_depth << " invalid argument" << std::endl;
        std::exit(1);
    } catch (const std::out_of_range& e) {
        std::cout << str_depth << " out of range" << std::endl;
        std::exit(1);
    }
    if (depth <= 0 || 60 < depth) {
        std::cout << "depth must be in [1, 60], got " << depth << std::endl;
        std::exit(1);
    }
    Board board;
    board.reset();
    uint64_t strt = tim();
    int res = minimax(&board, depth);
    std::cout << "minimax depth " << depth << " value " << res << " in " << tim() - strt << " ms" << std::endl;
}
